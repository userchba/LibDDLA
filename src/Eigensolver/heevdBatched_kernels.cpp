#include "lapack_impl.h"
#include "BLAS/blas_impl.h"
#include "ddla_connector.h"
#include "ddla_stream.h"
#include "helpers.h"
#include "instantiate.h"

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <type_traits>

namespace ddla {
namespace lapack_impl {

#if DDLA_HAS_GPU

template <typename R>
std::size_t stedc_batched_gpu_workspace_bytes(int n, int batchCount);

template <typename R>
void stedc_batched_gpu_launch(
    const DdlaHandle_t& handle,
    int n,
    int nev,
    R* d_d,
    R* d_e,
    R* d_Ztri,
    R* opt_u_sel,
    R* const* Warray,
    int* d_perm,
    int* infoArray,
    int batchCount,
    void* ws,
    std::size_t ws_bytes);

namespace {

constexpr int kBandB = 32;
constexpr int kSmallMaxN = 32;
constexpr int kSteqrBlock = 256;
constexpr int kSteqrMaxBatchSweeps = 2048;

inline std::size_t eig_align256(std::size_t bytes)
{
    return ((bytes + 255) / 256) * 256;
}

inline std::size_t chase_sweep_off(int n, int b, int sweep)
{
    const std::size_t s = static_cast<std::size_t>(sweep);
    return s * static_cast<std::size_t>(n - 2)
         - static_cast<std::size_t>(b) * (s * (s - 1) / 2);
}

inline std::size_t chase_total_packets(int n, int b)
{
    if (n < 3) return 0;
    const int max_sweeps = (n - 3) / b + 1;
    return chase_sweep_off(n, b, max_sweeps);
}

__device__ __forceinline__ std::size_t d_chase_sweep_off(int n, int b, int sweep)
{
    const std::size_t s = static_cast<std::size_t>(sweep);
    return s * static_cast<std::size_t>(n - 2)
         - static_cast<std::size_t>(b) * (s * (s - 1) / 2);
}

template <typename DevT, typename R>
__device__ __forceinline__ R ev_real(DevT x)
{
    if constexpr (std::is_same_v<DevT, R>) return x;
    else return x.real();
}

template <typename DevT, typename R>
__device__ __forceinline__ DevT ev_make_real(R r)
{
    if constexpr (std::is_same_v<DevT, R>) return r;
    else return DevT(r, R(0));
}

template <typename DevT, typename R>
__device__ __forceinline__ R ev_abs_sq(DevT x)
{
    if constexpr (std::is_same_v<DevT, R>) return x * x;
    else return x.real() * x.real() + x.imag() * x.imag();
}

template <typename DevT, typename R>
__device__ __forceinline__ R ev_abs(DevT x)
{
    if constexpr (std::is_same_v<DevT, R>) return fabs(x);
    else return hypot(x.real(), x.imag());
}

template <typename DevT, typename R>
__device__ __forceinline__ R ev_scale(DevT x)
{
    if constexpr (std::is_same_v<DevT, R>) return fabs(x);
    else return fmax(fabs(x.real()), fabs(x.imag()));
}

template <typename DevT, typename R>
__device__ __forceinline__ DevT ev_div_real(DevT x, R s)
{
    if constexpr (std::is_same_v<DevT, R>) return x / s;
    else return DevT(x.real() / s, x.imag() / s);
}

template <typename DevT, typename R>
__device__ __forceinline__ DevT ev_unit_phase(DevT x)
{
    if constexpr (std::is_same_v<DevT, R>) return x < R(0) ? DevT(-1) : DevT(1);
    else {
        const R sc = ev_scale<DevT, R>(x);
        if (sc == R(0)) return DevT(R(1), R(0));
        const R re = x.real() / sc;
        const R im = x.imag() / sc;
        const R rho = sqrt(re * re + im * im);
        return DevT(re / rho, im / rho);
    }
}

template <typename R>
__device__ __forceinline__ R warp_allsum_real(R v)
{
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) v += gpuShflXor32(v, mask);
    return v;
}

template <typename R>
__device__ __forceinline__ R warp_allmax_real(R v)
{
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) v = fmax(v, gpuShflXor32(v, mask));
    return v;
}

template <typename DevT, typename R>
__device__ __forceinline__ DevT warp_allsum_dev(DevT v)
{
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        if constexpr (std::is_same_v<DevT, R>) v += gpuShflXor32(v, mask);
        else v += DevT(gpuShflXor32(v.real(), mask), gpuShflXor32(v.imag(), mask));
    }
    return v;
}

template <typename DevT>
__device__ __forceinline__ DevT band_get(const DevT* band, int band_ld, int row, int col)
{
    return (row >= col)
        ? band[static_cast<std::size_t>(col) * band_ld + (row - col)]
        : detail::device_conj(band[static_cast<std::size_t>(row) * band_ld + (col - row)]);
}

// ---------------------------------------------------------------------------
// n == 1 trivial fast path
// ---------------------------------------------------------------------------
template <typename DevT, typename R>
__global__ void eig_n1_kernel(
    bool vectors, DevT* const* Aarray, R* const* Warray, DevT* const* Zarray,
    int* infoArray, int batchCount)
{
    const int b = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (b >= batchCount) return;
    Warray[b][0] = ev_real<DevT, R>(Aarray[b][0]);
    if (vectors) Zarray[b][0] = ev_make_real<DevT, R>(R(1));
    infoArray[b] = 0;
}

// ---------------------------------------------------------------------------
// Path A: small matrix (2 <= n <= 32) fused 1-CTA-per-matrix solver in LDS
// ---------------------------------------------------------------------------
template <typename DevT, typename R, int MAXN>
__device__ __forceinline__ void steqr_small_lds(
    int n, bool vectors, R* sD, R* sE, DevT* sQ_flat, int qld, int* info_out)
{
    const int lid = static_cast<int>(threadIdx.y) * 32 + static_cast<int>(threadIdx.x);
    const int nt = static_cast<int>(blockDim.x * blockDim.y);

    __shared__ R sAnorm, sC, sS;
    __shared__ int sL, sM, sInfo;

    if (lid == 0) {
        R mx = R(0);
        for (int i = 0; i < n; ++i) mx = fmax(mx, fabs(sD[i]));
        for (int i = 0; i < n - 1; ++i) mx = fmax(mx, fabs(sE[i]));
        sAnorm = mx;
        sInfo = 0;
        if (mx > R(0)) {
            const R inv = R(1) / mx;
            for (int i = 0; i < n; ++i) sD[i] *= inv;
            for (int i = 0; i < n - 1; ++i) sE[i] *= inv;
        }
        sM = n - 1;
    }
    __syncthreads();

    const R eps = (sizeof(R) == 4) ? R(1.1920928955078125e-7) : R(2.2204460492503131e-16);
    const R safmin = (sizeof(R) == 4) ? R(1.1754943508222875e-38) : R(2.2250738585072014e-308);
    const int max_iter = 30 * n;
    int iter = 0;

    if (sAnorm > R(0)) {
        while (true) {
            if (lid == 0) {
                while (sM > 0) {
                    const R thresh = eps * (fabs(sD[sM - 1]) + fabs(sD[sM])) + safmin;
                    if (fabs(sE[sM - 1]) <= thresh) {
                        sE[sM - 1] = R(0);
                        --sM;
                    } else {
                        break;
                    }
                }
                if (sM > 0) {
                    int l = sM - 1;
                    while (l > 0) {
                        const R thresh = eps * (fabs(sD[l - 1]) + fabs(sD[l])) + safmin;
                        if (fabs(sE[l - 1]) <= thresh) {
                            sE[l - 1] = R(0);
                            break;
                        }
                        --l;
                    }
                    sL = l;
                }
            }
            __syncthreads();
            if (sM == 0) break;
            if (iter >= max_iter) {
                if (lid == 0) sInfo = 1;
                __syncthreads();
                break;
            }
            ++iter;

            const int l = sL;
            const int m = sM;
            R x = R(0), z = R(0);
            if (lid == 0) {
                const R dd = R(0.5) * (sD[m - 1] - sD[m]);
                const R em = sE[m - 1];
                const R sd = (dd >= R(0)) ? R(1) : R(-1);
                const R mu = sD[m] - (em * em) / (dd + sd * hypot(dd, em));
                x = sD[l] - mu;
                z = sE[l];
            }
            for (int k = l; k < m; ++k) {
                if (lid == 0) {
                    const R r = hypot(x, z);
                    const R c = (r == R(0)) ? R(1) : (x / r);
                    const R s = (r == R(0)) ? R(0) : (-z / r);
                    if (k > l) sE[k - 1] = r;
                    const R a = sD[k];
                    const R b = sE[k];
                    const R d1 = sD[k + 1];
                    sD[k] = c * c * a - R(2) * c * s * b + s * s * d1;
                    sD[k + 1] = s * s * a + R(2) * c * s * b + c * c * d1;
                    sE[k] = c * s * (a - d1) + (c * c - s * s) * b;
                    if (k < m - 1) {
                        const R ek1 = sE[k + 1];
                        z = -s * ek1;
                        sE[k + 1] = c * ek1;
                        x = sE[k];
                    }
                    sC = c;
                    sS = s;
                }
                __syncthreads();
                if (vectors) {
                    const R c = sC;
                    const R s = sS;
                    for (int row = lid; row < n; row += nt) {
                        const DevT q0 = sQ_flat[row + k * qld];
                        const DevT q1 = sQ_flat[row + (k + 1) * qld];
                        sQ_flat[row + k * qld] = q0 * c - q1 * s;
                        sQ_flat[row + (k + 1) * qld] = q0 * s + q1 * c;
                    }
                    __syncthreads();
                }
            }
        }
        if (lid == 0) {
            for (int i = 0; i < n; ++i) sD[i] *= sAnorm;
        }
        __syncthreads();
    }
    if (lid == 0) *info_out = sInfo;
}

template <typename DevT, typename R, int MAXN>
__global__ void small_heevd_kernel(
    bool upper, bool vectors, int n, int nev,
    DevT* const* Aarray, int lda, R* const* Warray, DevT* const* Zarray, int ldz,
    int* infoArray, int batchCount)
{
    __shared__ DevT sA[MAXN * (MAXN + 1)];
    __shared__ DevT sQ[MAXN * (MAXN + 1)];
    __shared__ DevT sV[MAXN];
    __shared__ DevT sW[MAXN];
    __shared__ DevT sPhase[MAXN];
    __shared__ R sTauArr[MAXN];
    __shared__ R sD[MAXN];
    __shared__ R sE[MAXN];
    __shared__ R sTau;
    __shared__ DevT sDot;
    __shared__ int sPerm[MAXN];
    __shared__ int sInfo;

    const int ld = MAXN + 1;
    const int tx = static_cast<int>(threadIdx.x); // 0..31
    const int ty = static_cast<int>(threadIdx.y); // 0..3
    const int lid = ty * 32 + tx;
    const int nt = 128;

    for (int b = static_cast<int>(blockIdx.x); b < batchCount; b += static_cast<int>(gridDim.x)) {
        const DevT* const Ab = Aarray[b];
        for (int idx = lid; idx < n * n; idx += nt) {
            const int r = idx % n;
            const int c = idx / n;
            DevT val;
            if (r == c) {
                val = ev_make_real<DevT, R>(ev_real<DevT, R>(Ab[static_cast<long long>(r) + static_cast<long long>(c) * lda]));
            } else if ((upper && r < c) || (!upper && r > c)) {
                val = Ab[static_cast<long long>(r) + static_cast<long long>(c) * lda];
            } else {
                val = detail::device_conj(Ab[static_cast<long long>(c) + static_cast<long long>(r) * lda]);
            }
            sA[r + c * ld] = val;
            if (vectors) sQ[r + c * ld] = (r == c) ? ev_make_real<DevT, R>(R(1)) : DevT(0);
        }
        __syncthreads();

        // Householder tridiagonalization in LDS (k = 0..n-3).
        for (int k = 0; k < n - 2; ++k) {
            const int start = k + 1;
            const int len = n - start;
            if (lid == 0) {
                R sc = R(0);
                for (int r = 0; r < len; ++r) {
                    const DevT xv = sA[start + r + k * ld];
                    sV[r] = xv;
                    sc = fmax(sc, ev_scale<DevT, R>(xv));
                }
                if (sc == R(0)) {
                    sTau = R(0);
                    sTauArr[k] = R(0);
                    sV[0] = ev_make_real<DevT, R>(R(1));
                    for (int r = 1; r < len; ++r) sV[r] = DevT(0);
                    sA[start + k * ld] = DevT(0);
                } else {
                    R nrm2 = R(0);
                    for (int r = 0; r < len; ++r) {
                        sV[r] = ev_div_real<DevT, R>(sV[r], sc);
                        nrm2 += ev_abs_sq<DevT, R>(sV[r]);
                    }
                    const DevT alpha = -ev_unit_phase<DevT, R>(sV[0]) * sqrt(nrm2);
                    const DevT u0 = sV[0] - alpha;
                    sV[0] = ev_make_real<DevT, R>(R(1));
                    R vn2 = R(1);
                    for (int r = 1; r < len; ++r) {
                        sV[r] /= u0;
                        vn2 += ev_abs_sq<DevT, R>(sV[r]);
                    }
                    sTau = R(2) / vn2;
                    sTauArr[k] = sTau;
                    sA[start + k * ld] = alpha * sc;
                    for (int r = 1; r < len; ++r) sA[start + r + k * ld] = sV[r];
                }
            }
            __syncthreads();
            if (sTau == R(0)) continue;

            if (ty == 0 && tx < len) {
                DevT acc(0);
                for (int c = 0; c < len; ++c) acc += sA[start + tx + (start + c) * ld] * sV[c];
                sW[tx] = acc * sTau;
            }
            __syncthreads();
            if (lid == 0) {
                DevT dot(0);
                for (int r = 0; r < len; ++r) dot += detail::device_conj(sV[r]) * sW[r];
                const R corr = -R(0.5) * sTau * ev_real<DevT, R>(dot);
                for (int r = 0; r < len; ++r) sW[r] += sV[r] * corr;
            }
            __syncthreads();
            for (int idx = lid; idx < len * len; idx += nt) {
                const int r = idx % len;
                const int c = idx / len;
                DevT z = sA[start + r + (start + c) * ld]
                       - sV[r] * detail::device_conj(sW[c])
                       - sW[r] * detail::device_conj(sV[c]);
                if (r == c) z = ev_make_real<DevT, R>(ev_real<DevT, R>(z));
                sA[start + r + (start + c) * ld] = z;
            }
            __syncthreads();
        }

        // Extract diagonal d, real subdiagonal e, and diagonal phase D so T = D * T_real * D^H.
        if (lid == 0) {
            for (int i = 0; i < n; ++i) sD[i] = ev_real<DevT, R>(sA[i + i * ld]);
            sPhase[0] = ev_make_real<DevT, R>(R(1));
            for (int i = 0; i < n - 1; ++i) {
                const DevT eraw = sA[(i + 1) + i * ld];
                if constexpr (std::is_same_v<DevT, R>) {
                    sE[i] = eraw;
                } else {
                    sE[i] = ev_abs<DevT, R>(eraw);
                    sPhase[i + 1] = ev_unit_phase<DevT, R>(eraw) * sPhase[i];
                }
            }
        }
        __syncthreads();

        // Accumulate Q * D into sQ.
        if (vectors) {
            for (int k = n - 3; k >= 0; --k) {
                const int start = k + 1;
                const int len = n - start;
                if (lid == 0) {
                    sTau = sTauArr[k];
                    sV[0] = ev_make_real<DevT, R>(R(1));
                    for (int r = 1; r < len; ++r) sV[r] = sA[start + r + k * ld];
                }
                __syncthreads();
                if (sTau == R(0)) continue;
                // Apply H_k from left to sQ[start:n, start:n] (col c in start..n-1 parallel across threads).
                for (int c = start + lid; c < n; c += nt) {
                    DevT dot(0);
                    for (int r = 0; r < len; ++r) dot += detail::device_conj(sV[r]) * sQ[start + r + c * ld];
                    dot *= sTau;
                    for (int r = 0; r < len; ++r) sQ[start + r + c * ld] -= sV[r] * dot;
                }
                __syncthreads();
            }
            if constexpr (!std::is_same_v<DevT, R>) {
                for (int idx = lid; idx < n * n; idx += nt) {
                    const int r = idx % n;
                    const int c = idx / n;
                    sQ[r + c * ld] *= sPhase[c];
                }
                __syncthreads();
            }
        }
        (void)sDot;

        steqr_small_lds<DevT, R, MAXN>(n, vectors, sD, sE, sQ, ld, &sInfo);

        if (lid == 0) {
            for (int i = 0; i < n; ++i) sPerm[i] = i;
            for (int i = 0; i < n; ++i) {
                int best = i;
                for (int j = i + 1; j < n; ++j) {
                    if (sD[sPerm[j]] < sD[sPerm[best]]) best = j;
                }
                const int tmp = sPerm[i];
                sPerm[i] = sPerm[best];
                sPerm[best] = tmp;
            }
            for (int i = 0; i < n; ++i) Warray[b][i] = sD[sPerm[i]];
            infoArray[b] = sInfo;
        }
        __syncthreads();

        if (vectors && nev > 0) {
            DevT* const Zb = Zarray[b];
            for (int idx = lid; idx < n * nev; idx += nt) {
                const int r = idx % n;
                const int c = idx / n;
                Zb[static_cast<long long>(r) + static_cast<long long>(c) * ldz] = sQ[r + sPerm[c] * ld];
            }
            __syncthreads();
        }
    }
}

// ---------------------------------------------------------------------------
// Path B Stage 1: HE2HB panel geqr2 + larft + band copy (b = 32)
// ---------------------------------------------------------------------------
template <typename DevT, typename R, int B>
__global__ void he2hb_copy_last_diag_kernel(
    int k, int n, DevT* const* Aarray, int lda,
    DevT* band_base, std::size_t band_stride, int band_ld, int batchCount)
{
    const int tail_n = n - k;
    const int lid = static_cast<int>(threadIdx.x);
    for (int b = static_cast<int>(blockIdx.x); b < batchCount; b += static_cast<int>(gridDim.x)) {
        const DevT* const A = Aarray[b];
        DevT* const band = band_base + static_cast<std::size_t>(b) * band_stride;
        for (int idx = lid; idx < tail_n * tail_n; idx += static_cast<int>(blockDim.x)) {
            const int r = idx % tail_n;
            const int c = idx / tail_n;
            if (r >= c) {
                DevT v = A[static_cast<long long>(k + r) + static_cast<long long>(k + c) * lda];
                if (r == c) v = ev_make_real<DevT, R>(ev_real<DevT, R>(v));
                band[static_cast<std::size_t>(k + c) * band_ld + (r - c)] = v;
            }
        }
    }
}

// Panel factorization of A[k+B : n, k : k+B] (m x B), writing V_k (m x jb) in-place,
// R (upper triangle of band) to band, diagonal block A[k:k+B, k:k+B] to band,
// and T_k (jb x jb upper triangular, ldt = B) to T_all.
template <typename DevT, typename R, int B>
__global__ void he2hb_panel_kernel(
    int k, int n, int panel_idx,
    DevT* const* Aarray, int lda,
    DevT* band_base, std::size_t band_stride, int band_ld,
    DevT* T_base, std::size_t T_stride,
    int batchCount)
{
    const int m = n - k - B;
    const int jb = min(B, m);
    const int lane = static_cast<int>(threadIdx.x); // 0..31
    const int warp = static_cast<int>(threadIdx.y); // 0..7
    const int lid = warp * 32 + lane;
    const int nt = 256;
    const long long ld = static_cast<long long>(lda);

    __shared__ R sRedR[8];
    __shared__ R sScale, sNorm2, sTauCur;
    __shared__ DevT sAlpha, sU0;
    __shared__ R sTau[B];
    __shared__ DevT sT[B * (B + 1)];
    __shared__ DevT sZ[B];

    for (int b = static_cast<int>(blockIdx.x); b < batchCount; b += static_cast<int>(gridDim.x)) {
        DevT* const A = Aarray[b];
        DevT* const band = band_base + static_cast<std::size_t>(b) * band_stride;
        DevT* const Tout = T_base + static_cast<std::size_t>(b) * T_stride
                           + static_cast<std::size_t>(panel_idx) * (B * B);

        // 1. Copy lower triangle of diagonal block A[k:k+B, k:k+B] into band.
        for (int idx = lid; idx < B * B; idx += nt) {
            const int r = idx % B;
            const int c = idx / B;
            if (r >= c) {
                DevT v = A[static_cast<long long>(k + r) + static_cast<long long>(k + c) * ld];
                if (r == c) v = ev_make_real<DevT, R>(ev_real<DevT, R>(v));
                band[static_cast<std::size_t>(k + c) * band_ld + (r - c)] = v;
            }
        }
        __syncthreads();

        // 2. Householder QR on A[k+B:n, k:k+B].
        for (int j = 0; j < jb; ++j) {
            const int row0 = k + B + j;
            const int len = m - j;
            DevT* const colj = A + static_cast<long long>(row0) + static_cast<long long>(k + j) * ld;

            R my_max = R(0);
            for (int r = lid; r < len; r += nt) my_max = fmax(my_max, ev_scale<DevT, R>(colj[r]));
            my_max = warp_allmax_real<R>(my_max);
            if (lane == 0) sRedR[warp] = my_max;
            __syncthreads();
            if (lid == 0) {
                R mx = R(0);
                for (int w = 0; w < 8; ++w) mx = fmax(mx, sRedR[w]);
                sScale = mx;
            }
            __syncthreads();

            if (sScale == R(0)) {
                if (lid == 0) {
                    sTauCur = R(0);
                    sTau[j] = R(0);
                    band[static_cast<std::size_t>(k + j) * band_ld + B] = DevT(0);
                    colj[0] = ev_make_real<DevT, R>(R(1));
                }
                for (int r = lid + 1; r < len; r += nt) colj[r] = DevT(0);
                __syncthreads();
            } else {
                const R inv_sc = R(1) / sScale;
                R my_n2 = R(0);
                for (int r = lid; r < len; r += nt) {
                    const DevT v = colj[r] * inv_sc;
                    my_n2 += ev_abs_sq<DevT, R>(v);
                }
                my_n2 = warp_allsum_real<R>(my_n2);
                if (lane == 0) sRedR[warp] = my_n2;
                __syncthreads();
                if (lid == 0) {
                    R n2 = R(0);
                    for (int w = 0; w < 8; ++w) n2 += sRedR[w];
                    sNorm2 = n2;
                    const DevT x0 = colj[0] * inv_sc;
                    const DevT alpha = -ev_unit_phase<DevT, R>(x0) * sqrt(n2);
                    sAlpha = alpha;
                    sU0 = x0 - alpha;
                    band[static_cast<std::size_t>(k + j) * band_ld + B] = alpha * sScale;
                }
                __syncthreads();

                const DevT u0_inv = ev_make_real<DevT, R>(R(1)) / sU0;
                R my_vn2 = R(0);
                for (int r = lid; r < len; r += nt) {
                    DevT vn = (r == 0) ? ev_make_real<DevT, R>(R(1)) : ((colj[r] * inv_sc) * u0_inv);
                    colj[r] = vn;
                    my_vn2 += ev_abs_sq<DevT, R>(vn);
                }
                my_vn2 = warp_allsum_real<R>(my_vn2);
                if (lane == 0) sRedR[warp] = my_vn2;
                __syncthreads();
                if (lid == 0) {
                    R vn2 = R(0);
                    for (int w = 0; w < 8; ++w) vn2 += sRedR[w];
                    sTauCur = R(2) / vn2;
                    sTau[j] = sTauCur;
                }
                __syncthreads();

                // Apply H_j from left to trailing columns c = j+1 .. B-1 (1 warp per column).
                const R tau = sTauCur;
                for (int c = j + 1 + warp; c < B; c += 8) {
                    DevT* const colc = A + static_cast<long long>(row0) + static_cast<long long>(k + c) * ld;
                    DevT dot(0);
                    for (int r = lane; r < len; r += 32) dot += detail::device_conj(colj[r]) * colc[r];
                    dot = warp_allsum_dev<DevT, R>(dot) * tau;
                    for (int r = lane; r < len; r += 32) colc[r] -= colj[r] * dot;
                }
                __syncthreads();
            }

            // Copy row j of R (cols j+1..B-1) into band.
            if (warp == 0 && j + 1 + lane < B) {
                const int c = j + 1 + lane;
                band[static_cast<std::size_t>(k + c) * band_ld + (B + j - c)] =
                    A[static_cast<long long>(row0) + static_cast<long long>(k + c) * ld];
            }
            __syncthreads();
        }

        // Zero strictly upper triangle of V_k (rows 0..jb-1, cols j > i).
        for (int idx = lid; idx < jb * jb; idx += nt) {
            const int i = idx % jb;
            const int j = idx / jb;
            if (i < j) A[static_cast<long long>(k + B + i) + static_cast<long long>(k + j) * ld] = DevT(0);
            sT[i + j * (B + 1)] = DevT(0);
        }
        __syncthreads();

        // 3. Build upper-triangular T_k (jb x jb) in sT (larft 'F', 'C').
        const int tld = B + 1;
        for (int j = 0; j < jb; ++j) {
            const R tau_j = sTau[j];
            if (j > 0 && tau_j != R(0)) {
                const DevT* const vj = A + static_cast<long long>(k + B + j) + static_cast<long long>(k + j) * ld;
                const int len = m - j;
                for (int c = warp; c < j; c += 8) {
                    const DevT* const vc = A + static_cast<long long>(k + B + j) + static_cast<long long>(k + c) * ld;
                    DevT dot(0);
                    for (int r = lane; r < len; r += 32) dot += detail::device_conj(vc[r]) * vj[r];
                    dot = warp_allsum_dev<DevT, R>(dot);
                    if (lane == 0) sZ[c] = dot * (-tau_j);
                }
                __syncthreads();
                if (warp == 0 && lane < j) {
                    const int r = lane;
                    DevT acc(0);
                    for (int c = r; c < j; ++c) acc += sT[r + c * tld] * sZ[c];
                    sT[r + j * tld] = acc;
                }
                __syncthreads();
            }
            if (lid == 0) sT[j + j * tld] = ev_make_real<DevT, R>(tau_j);
            __syncthreads();
        }

        // Write T_k (jb x jb) into Tout with ld = B (zero outside jb x jb).
        for (int idx = lid; idx < B * B; idx += nt) {
            const int r = idx % B;
            const int c = idx / B;
            Tout[r + c * B] = (r < jb && c < jb && r <= c) ? sT[r + c * tld] : DevT(0);
        }
        __syncthreads();
    }
}

template <typename DevT>
__global__ void fill_stage1_ptrs_kernel(
    int k, int b_width, int panel_idx, int n, int nev,
    DevT* const* Aarray, int lda,
    DevT* T_base, std::size_t T_stride,
    DevT* U_base, DevT* W0_base, DevT* G_base, DevT* C_base,
    DevT* Zcol_base, int batchCount,
    DevT** pA22, DevT** pVk, DevT** pTk, DevT** pU, DevT** pW0, DevT** pG, DevT** pC, DevT** pZ)
{
    const int b = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (b >= batchCount) return;
    const long long ld = static_cast<long long>(lda);
    DevT* const A = Aarray[b];
    const std::size_t u_stride = static_cast<std::size_t>(n) * b_width;
    const std::size_t g_stride = static_cast<std::size_t>(b_width) * b_width;
    pA22[b] = A + static_cast<long long>(k + b_width) * (ld + 1);
    pVk[b] = A + static_cast<long long>(k + b_width) + static_cast<long long>(k) * ld;
    pTk[b] = T_base + static_cast<std::size_t>(b) * T_stride + static_cast<std::size_t>(panel_idx) * g_stride;
    pU[b] = U_base + static_cast<std::size_t>(b) * u_stride;
    pW0[b] = W0_base + static_cast<std::size_t>(b) * u_stride;
    pG[b] = G_base + static_cast<std::size_t>(b) * g_stride;
    pC[b] = C_base + static_cast<std::size_t>(b) * g_stride;
    if (pZ) {
        pZ[b] = Zcol_base + static_cast<std::size_t>(b) * (static_cast<std::size_t>(n) * nev)
              + static_cast<std::size_t>(k + b_width);
    }
}

// ---------------------------------------------------------------------------
// Path B Stage 2: SB2ST / HB2ST 1-CTA-per-matrix warp-parallel bulge chase
// ---------------------------------------------------------------------------
template <typename DevT, typename R, int B>
__device__ __forceinline__ void sb2st_apply_event(
    bool save_packets, int n, int stage, int sweep, int band_ld,
    DevT* band, DevT* pkts,
    DevT* sV, DevT* sW, DevT& sU0, R& sTau)
{
    const int lane = static_cast<int>(threadIdx.x); // 0..31
    const int warp = static_cast<int>(threadIdx.y); // 0..3
    const int lid = warp * 32 + lane;
    const int nt = 128;

    const int start = stage + 1 + sweep * B;
    if (start >= n - 1) return;
    const int ell = min(B, n - start);
    const int end = start + ell;
    const int target = (sweep == 0) ? stage : (start - B);
    const int stop = min(n, end + B);

    if (warp == 0) {
        const DevT xv = (lane < ell) ? band_get(band, band_ld, start + lane, target) : DevT(0);
        const R sc = warp_allmax_real<R>(ev_scale<DevT, R>(xv));
        if (sc == R(0)) {
            if (lane == 0) {
                sTau = R(0);
                sU0 = ev_make_real<DevT, R>(R(1));
                sV[0] = ev_make_real<DevT, R>(R(1));
                band[static_cast<std::size_t>(target) * band_ld + (start - target)] = DevT(0);
            } else if (lane < ell) {
                sV[lane] = DevT(0);
                band[static_cast<std::size_t>(target) * band_ld + (start + lane - target)] = DevT(0);
            }
        } else {
            const DevT yv = (lane < ell) ? ev_div_real<DevT, R>(xv, sc) : DevT(0);
            const R nrm2 = warp_allsum_real<R>(ev_abs_sq<DevT, R>(yv));
            if (lane < ell) sV[lane] = yv;
            if (lane == 0) {
                const R r = sqrt(nrm2);
                const DevT alpha = -ev_unit_phase<DevT, R>(yv) * r;
                sU0 = yv - alpha;
                sTau = R(1) + ev_abs<DevT, R>(yv) / r;
                band[static_cast<std::size_t>(target) * band_ld + (start - target)] = alpha * sc;
            } else if (lane < ell) {
                band[static_cast<std::size_t>(target) * band_ld + (start + lane - target)] = DevT(0);
            }
        }
    }
    __syncthreads();

    if (warp == 0) {
        if (sTau != R(0)) {
            if (lane == 0) sV[0] = ev_make_real<DevT, R>(R(1));
            else if (lane < ell) sV[lane] = sV[lane] / sU0;
        }
        if (pkts) {
            const std::size_t p_off = (d_chase_sweep_off(n, B, sweep) + static_cast<std::size_t>(stage)) * B;
            if (lane < B) {
                pkts[p_off + lane] = (lane == 0) ? ev_make_real<DevT, R>(sTau)
                                   : ((lane < ell && sTau != R(0)) ? sV[lane] : DevT(0));
            }
        }
    }
    __syncthreads();
    if (sTau == R(0)) return;

    const R tau = sTau;
    for (int r = warp; r < ell; r += 4) {
        const DevT a_rc = (lane < ell) ? band_get(band, band_ld, start + r, start + lane) : DevT(0);
        const DevT dot = warp_allsum_dev<DevT, R>(a_rc * ((lane < ell) ? sV[lane] : DevT(0)));
        if (lane == 0) sW[r] = dot * tau;
    }
    __syncthreads();
    if (warp == 0) {
        const DevT d_vw = warp_allsum_dev<DevT, R>((lane < ell) ? (detail::device_conj(sV[lane]) * sW[lane]) : DevT(0));
        const R corr = -R(0.5) * tau * ev_real<DevT, R>(d_vw);
        if (lane < ell) sW[lane] += sV[lane] * corr;
    }
    __syncthreads();

    for (int q = lid; q < ell * ell; q += nt) {
        const int r = q % ell;
        const int c = q / ell;
        if (r >= c) {
            DevT z = band_get(band, band_ld, start + r, start + c)
                   - sV[r] * detail::device_conj(sW[c])
                   - sW[r] * detail::device_conj(sV[c]);
            if (r == c) z = ev_make_real<DevT, R>(ev_real<DevT, R>(z));
            band[static_cast<std::size_t>(start + c) * band_ld + (r - c)] = z;
        }
    }
    for (int c = target + 1 + warp; c < start; c += 4) {
        const DevT val = (lane < ell) ? band_get(band, band_ld, start + lane, c) : DevT(0);
        const DevT dot = warp_allsum_dev<DevT, R>(
            (lane < ell) ? (detail::device_conj(sV[lane]) * val) : DevT(0));
        if (lane < ell) {
            band[static_cast<std::size_t>(c) * band_ld + (start + lane - c)] =
                val - sV[lane] * (dot * tau);
        }
    }
    for (int r = end + warp; r < stop; r += 4) {
        const DevT val = (lane < ell) ? band_get(band, band_ld, r, start + lane) : DevT(0);
        const DevT dot = warp_allsum_dev<DevT, R>(
            (lane < ell) ? (val * sV[lane]) : DevT(0));
        if (lane < ell) {
            band[static_cast<std::size_t>(start + lane) * band_ld + (r - start - lane)] =
                val - (dot * tau) * detail::device_conj(sV[lane]);
        }
    }
    __syncthreads();
}

__device__ __forceinline__ int acq_load_agent(const int* p)
{
#if defined(DDLA_USE_HIP)
    return __hip_atomic_load(p, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    int v;
    asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
#else
    int v = atomicAdd(const_cast<int*>(p), 0);
    __threadfence();
    return v;
#endif
}

__device__ __forceinline__ int acq_rel_add_agent(int* p, int v)
{
#if defined(DDLA_USE_HIP)
    return __hip_atomic_fetch_add(p, v, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    int old;
    asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;" : "=r"(old) : "l"(p), "r"(v) : "memory");
    return old;
#else
    __threadfence();
    int old = atomicAdd(p, v);
    __threadfence();
    return old;
#endif
}

__device__ __forceinline__ void rel_store_agent(int* p, int v)
{
#if defined(DDLA_USE_HIP)
    __hip_atomic_store(p, v, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("st.release.gpu.global.s32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
#else
    __threadfence();
    atomicExch(p, v);
#endif
}

// Single-launch persistent wavefront SB2ST/HB2ST: gridDim.x = workers_per_batch,
// strictly <= hardware resident CTAs so spinning on stage-1 is deadlock-free.
template <typename DevT, typename R, int B>
__global__ void sb2st_persistent_wavefront_kernel(
    bool save_packets, int n,
    DevT* band_base, std::size_t band_stride, int band_ld,
    DevT* pkt_base, std::size_t pkt_stride,
    int* progress_base, int batchCount)
{
    __shared__ DevT sV[B];
    __shared__ DevT sW[B];
    __shared__ DevT sU0;
    __shared__ R sTau;
    const int wid = static_cast<int>(blockIdx.x);
    const int nworkers = static_cast<int>(gridDim.x);
    const int b = static_cast<int>(blockIdx.y);
    if (b >= batchCount) return;

    const int lid = static_cast<int>(threadIdx.y) * 32 + static_cast<int>(threadIdx.x);
    DevT* const band = band_base + static_cast<std::size_t>(b) * band_stride;
    DevT* const pkts = save_packets ? (pkt_base + static_cast<std::size_t>(b) * pkt_stride) : nullptr;
    int* const prog = progress_base + static_cast<std::size_t>(b) * n;

    for (int stage = wid; stage < n - 2; stage += nworkers) {
        for (int sweep = 0; ; ++sweep) {
            const int start = stage + 1 + sweep * B;
            if (start >= n - 1) break;
            if (stage > 0) {
                // Match multi-launch level = 3*stage + sweep: stage-1 must finish
                // sweeps 0..min(sweep+2, last_sweep(stage-1)) because (stage-1, sweep+2)
                // shares corner (stage+(sweep+2)*B, stage+(sweep+1)*B) with (stage, sweep).
                int prev_need = sweep + 1;
                if (stage + (sweep + 1) * B < n - 1) prev_need = sweep + 2;
                if (stage + (sweep + 2) * B < n - 1) prev_need = sweep + 3;
                if (lid == 0) {
                    while (acq_load_agent(&prog[stage - 1]) < prev_need) {
#if defined(DDLA_USE_HIP)
                        __builtin_amdgcn_s_sleep(1);
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
                        __nanosleep(64);
#endif
                    }
                }
                __syncthreads();
            }
            sb2st_apply_event<DevT, R, B>(save_packets, n, stage, sweep, band_ld, band, pkts, sV, sW, sU0, sTau);
            if (lid == 0) {
                rel_store_agent(&prog[stage], sweep + 1);
            }
            __syncthreads();
        }
    }
}

template <typename DevT, typename R, int B>
__global__ void sb2st_wavefront_step_kernel(
    bool save_packets, int n, int lo, std::uint64_t level,
    DevT* band_base, std::size_t band_stride, int band_ld,
    DevT* pkt_base, std::size_t pkt_stride, int batchCount)
{
    __shared__ DevT sV[B];
    __shared__ DevT sW[B];
    __shared__ DevT sU0;
    __shared__ R sTau;
    const int stage = lo + static_cast<int>(blockIdx.x);
    const int sweep = static_cast<int>(level - 3ULL * static_cast<std::uint64_t>(stage));
    for (int b = static_cast<int>(blockIdx.y); b < batchCount; b += static_cast<int>(gridDim.y)) {
        DevT* const band = band_base + static_cast<std::size_t>(b) * band_stride;
        DevT* const pkts = save_packets ? (pkt_base + static_cast<std::size_t>(b) * pkt_stride) : nullptr;
        sb2st_apply_event<DevT, R, B>(save_packets, n, stage, sweep, band_ld, band, pkts, sV, sW, sU0, sTau);
    }
}

template <typename DevT, typename R>
__global__ void extract_tridiag_kernel(
    bool compute_phase, int n, const DevT* band_base, std::size_t band_stride, int band_ld,
    R* d_base, R* e_base, DevT* phase_base, int batchCount)
{
    const int lid = static_cast<int>(threadIdx.x);
    const int nt = static_cast<int>(blockDim.x);
    for (int b = static_cast<int>(blockIdx.x); b < batchCount; b += static_cast<int>(gridDim.x)) {
        const DevT* const band = band_base + static_cast<std::size_t>(b) * band_stride;
        R* const db = d_base + static_cast<std::size_t>(b) * n;
        R* const eb = e_base + static_cast<std::size_t>(b) * n;
        for (int i = lid; i < n; i += nt) {
            db[i] = ev_real<DevT, R>(band[static_cast<std::size_t>(i) * band_ld]);
        }
        if (compute_phase && phase_base) {
            if (lid == 0) {
                DevT* const pb = phase_base + static_cast<std::size_t>(b) * n;
                pb[0] = ev_make_real<DevT, R>(R(1));
                for (int i = 0; i < n - 1; ++i) {
                    const DevT eraw = band[static_cast<std::size_t>(i) * band_ld + 1];
                    eb[i] = ev_abs<DevT, R>(eraw);
                    pb[i + 1] = ev_unit_phase<DevT, R>(eraw) * pb[i];
                }
                eb[n - 1] = R(0);
            }
        } else {
            for (int i = lid; i < n - 1; i += nt) {
                const DevT eraw = band[static_cast<std::size_t>(i) * band_ld + 1];
                if constexpr (std::is_same_v<DevT, R>) eb[i] = eraw;
                else eb[i] = ev_abs<DevT, R>(eraw);
            }
            if (lid == 0) eb[n - 1] = R(0);
        }
        __syncthreads();
    }
}

template <typename DevT, typename R, int B>
__global__ void sb2st_batched_kernel(
    bool save_packets, bool compute_phase, int n,
    DevT* band_base, std::size_t band_stride, int band_ld,
    DevT* pkt_base, std::size_t pkt_stride,
    R* d_base, R* e_base, DevT* phase_base, int batchCount)
{
    const int lid = static_cast<int>(threadIdx.y) * 32 + static_cast<int>(threadIdx.x);
    const int nt = 128;

    __shared__ DevT sV[B];
    __shared__ DevT sW[B];
    __shared__ DevT sU0;
    __shared__ R sTau;

    for (int b = static_cast<int>(blockIdx.x); b < batchCount; b += static_cast<int>(gridDim.x)) {
        DevT* const band = band_base + static_cast<std::size_t>(b) * band_stride;
        DevT* const pkts = save_packets ? (pkt_base + static_cast<std::size_t>(b) * pkt_stride) : nullptr;

        for (int stage = 0; stage < n - 2; ++stage) {
            for (int sweep = 0; ; ++sweep) {
                const int start = stage + 1 + sweep * B;
                if (start >= n - 1) break;
                sb2st_apply_event<DevT, R, B>(save_packets, n, stage, sweep, band_ld, band, pkts, sV, sW, sU0, sTau);
            }
        }

        // Extract d, real e, and (for complex vectors) phase diagonal D so T = D * T_real * D^H.
        R* const db = d_base + static_cast<std::size_t>(b) * n;
        R* const eb = e_base + static_cast<std::size_t>(b) * n;
        for (int i = lid; i < n; i += nt) {
            db[i] = ev_real<DevT, R>(band[static_cast<std::size_t>(i) * band_ld]);
        }
        if (compute_phase && phase_base) {
            if (lid == 0) {
                DevT* const pb = phase_base + static_cast<std::size_t>(b) * n;
                pb[0] = ev_make_real<DevT, R>(R(1));
                for (int i = 0; i < n - 1; ++i) {
                    const DevT eraw = band[static_cast<std::size_t>(i) * band_ld + 1];
                    eb[i] = ev_abs<DevT, R>(eraw);
                    pb[i + 1] = ev_unit_phase<DevT, R>(eraw) * pb[i];
                }
                eb[n - 1] = R(0);
            }
        } else {
            for (int i = lid; i < n - 1; i += nt) {
                const DevT eraw = band[static_cast<std::size_t>(i) * band_ld + 1];
                if constexpr (std::is_same_v<DevT, R>) eb[i] = eraw;
                else eb[i] = ev_abs<DevT, R>(eraw);
            }
            if (lid == 0) eb[n - 1] = R(0);
        }
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------
// Path B Stage 3: Batched real symmetric tridiagonal eigensolver (steqr)
// ---------------------------------------------------------------------------
template <typename R>
__global__ void steqr_batched_kernel(
    bool vectors, int n,
    R* d_base, R* e_base, R* Ztri_base, R* const* Warray,
    int* perm_base, int* infoArray, int batchCount)
{
    __shared__ R sC[kSteqrMaxBatchSweeps];
    __shared__ R sS[kSteqrMaxBatchSweeps];
    __shared__ R sAnorm;
    __shared__ int sL, sM, sChunkStart, sChunkLen, sInfo;

    const int lid = static_cast<int>(threadIdx.x);
    const int nt = static_cast<int>(blockDim.x);
    const R eps = (sizeof(R) == 4) ? R(1.1920928955078125e-7) : R(2.2204460492503131e-16);
    const R safmin = (sizeof(R) == 4) ? R(1.1754943508222875e-38) : R(2.2250738585072014e-308);

    for (int b = static_cast<int>(blockIdx.x); b < batchCount; b += static_cast<int>(gridDim.x)) {
        R* const d = d_base + static_cast<std::size_t>(b) * n;
        R* const e = e_base + static_cast<std::size_t>(b) * n;
        R* const Z = vectors ? (Ztri_base + static_cast<std::size_t>(b) * (static_cast<std::size_t>(n) * n)) : nullptr;

        if (vectors) {
            const std::size_t nn = static_cast<std::size_t>(n) * n;
            for (std::size_t idx = lid; idx < nn; idx += nt) {
                const int r = static_cast<int>(idx % n);
                const int c = static_cast<int>(idx / n);
                Z[idx] = (r == c) ? R(1) : R(0);
            }
        }
        if (lid == 0) {
            R mx = R(0);
            for (int i = 0; i < n; ++i) mx = fmax(mx, fabs(d[i]));
            for (int i = 0; i < n - 1; ++i) mx = fmax(mx, fabs(e[i]));
            sAnorm = mx;
            sInfo = 0;
            if (mx > R(0)) {
                const R inv = R(1) / mx;
                for (int i = 0; i < n; ++i) d[i] *= inv;
                for (int i = 0; i < n - 1; ++i) e[i] *= inv;
            }
            sM = n - 1;
        }
        __syncthreads();

        if (sAnorm > R(0)) {
            const int max_iter = 30 * n;
            int iter = 0;
            while (true) {
                if (lid == 0) {
                    while (sM > 0) {
                        const R thresh = eps * (fabs(d[sM - 1]) + fabs(d[sM])) + safmin;
                        if (fabs(e[sM - 1]) <= thresh) {
                            e[sM - 1] = R(0);
                            --sM;
                        } else {
                            break;
                        }
                    }
                    if (sM > 0) {
                        int l = sM - 1;
                        while (l > 0) {
                            const R thresh = eps * (fabs(d[l - 1]) + fabs(d[l])) + safmin;
                            if (fabs(e[l - 1]) <= thresh) {
                                e[l - 1] = R(0);
                                break;
                            }
                            --l;
                        }
                        sL = l;
                    }
                }
                __syncthreads();
                if (sM == 0) break;
                if (iter >= max_iter) {
                    if (lid == 0) sInfo = 1;
                    __syncthreads();
                    break;
                }
                ++iter;

                const int l = sL;
                const int m = sM;
                R x = R(0), z = R(0);
                if (lid == 0) {
                    const R dd = R(0.5) * (d[m - 1] - d[m]);
                    const R em = e[m - 1];
                    const R sd = (dd >= R(0)) ? R(1) : R(-1);
                    const R mu = d[m] - (em * em) / (dd + sd * hypot(dd, em));
                    x = d[l] - mu;
                    z = e[l];
                }

                for (int cs = l; cs < m; cs += kSteqrMaxBatchSweeps) {
                    const int clen = min(kSteqrMaxBatchSweeps, m - cs);
                    if (lid == 0) {
                        sChunkStart = cs;
                        sChunkLen = clen;
                        for (int q = 0; q < clen; ++q) {
                            const int k = cs + q;
                            const R r = hypot(x, z);
                            const R c = (r == R(0)) ? R(1) : (x / r);
                            const R s = (r == R(0)) ? R(0) : (-z / r);
                            if (k > l) e[k - 1] = r;
                            const R a = d[k];
                            const R bval = e[k];
                            const R d1 = d[k + 1];
                            d[k] = c * c * a - R(2) * c * s * bval + s * s * d1;
                            d[k + 1] = s * s * a + R(2) * c * s * bval + c * c * d1;
                            e[k] = c * s * (a - d1) + (c * c - s * s) * bval;
                            if (k < m - 1) {
                                const R ek1 = e[k + 1];
                                z = -s * ek1;
                                e[k + 1] = c * ek1;
                                x = e[k];
                            }
                            sC[q] = c;
                            sS[q] = s;
                        }
                    }
                    __syncthreads();
                    if (vectors) {
                        const int base_k = sChunkStart;
                        const int len_k = sChunkLen;
                        for (int row = lid; row < n; row += nt) {
                            R q0 = Z[row + static_cast<std::size_t>(base_k) * n];
                            for (int q = 0; q < len_k; ++q) {
                                const int k = base_k + q;
                                const R c = sC[q];
                                const R s = sS[q];
                                const R q1 = Z[row + static_cast<std::size_t>(k + 1) * n];
                                Z[row + static_cast<std::size_t>(k) * n] = q0 * c - q1 * s;
                                q0 = q0 * s + q1 * c;
                            }
                            Z[row + static_cast<std::size_t>(base_k + len_k) * n] = q0;
                        }
                        __syncthreads();
                    }
                }
            }
            if (lid == 0) {
                for (int i = 0; i < n; ++i) d[i] *= sAnorm;
            }
            __syncthreads();
        }

        if (lid == 0) {
            int* const perm = perm_base + static_cast<std::size_t>(b) * n;
            for (int i = 0; i < n; ++i) perm[i] = i;
            // Shell sort (O(n log^{1.5} n) in-place, tiny code, no recursion).
            for (int gap = n / 2; gap > 0; gap /= 2) {
                for (int i = gap; i < n; ++i) {
                    const int key = perm[i];
                    const R kd = d[key];
                    int j = i;
                    while (j >= gap && d[perm[j - gap]] > kd) {
                        perm[j] = perm[j - gap];
                        j -= gap;
                    }
                    perm[j] = key;
                }
            }
            for (int i = 0; i < n; ++i) Warray[b][i] = d[perm[i]];
            infoArray[b] = sInfo;
        }
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------
// Path B Stage 4: pack Z_row -> apply chase reflectors -> transpose -> WY
// ---------------------------------------------------------------------------
template <typename DevT, typename R>
__global__ void pack_zrow_kernel(
    int n, int nev, const R* Ztri_base, const DevT* phase_base,
    const int* perm_base, DevT* Zrow_base, int batchCount)
{
    const int col = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int row = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);
    if (col >= nev || row >= n) return;
    for (int b = static_cast<int>(blockIdx.z); b < batchCount; b += static_cast<int>(gridDim.z)) {
        const int src_col = perm_base[static_cast<std::size_t>(b) * n + col];
        const R zv = Ztri_base[static_cast<std::size_t>(b) * (static_cast<std::size_t>(n) * n)
                             + static_cast<std::size_t>(src_col) * n + row];
        DevT out = ev_make_real<DevT, R>(zv);
        if constexpr (!std::is_same_v<DevT, R>) {
            out = phase_base[static_cast<std::size_t>(b) * n + row] * zv;
        }
        Zrow_base[static_cast<std::size_t>(b) * (static_cast<std::size_t>(n) * nev)
                + static_cast<std::size_t>(row) * nev + col] = out;
    }
}

// Coalesced column-per-thread Householder replay: adjacent threads access adjacent
// columns of row-major Z_row, and reflector sV[0..ell-1] is broadcast via LDS.
template <typename DevT, typename R, int B>
__global__ void apply_chase_batched_kernel(
    int n, int nev, const DevT* pkt_base, std::size_t pkt_stride,
    DevT* Zrow_base, int batchCount)
{
    __shared__ DevT sV[B];
    __shared__ R sTau;
    const int tid = static_cast<int>(threadIdx.x); // 0..63
    const int col = static_cast<int>(blockIdx.x) * 64 + tid;
    const bool active = (col < nev);

    for (int b = static_cast<int>(blockIdx.y); b < batchCount; b += static_cast<int>(gridDim.y)) {
        const DevT* const pkts = pkt_base + static_cast<std::size_t>(b) * pkt_stride;
        DevT* const Z = Zrow_base + static_cast<std::size_t>(b) * (static_cast<std::size_t>(n) * nev);

        for (int stage = n - 3; stage >= 0; --stage) {
            const int last_sweep = (n - 3 - stage) / B;
            for (int sweep = last_sweep; sweep >= 0; --sweep) {
                const int start = stage + 1 + sweep * B;
                const int ell = min(B, n - start);
                const std::size_t p_off = (d_chase_sweep_off(n, B, sweep) + static_cast<std::size_t>(stage)) * B;
                if (tid == 0) {
                    sTau = ev_real<DevT, R>(pkts[p_off]);
                    sV[0] = ev_make_real<DevT, R>(R(1));
                } else if (tid < ell) {
                    sV[tid] = pkts[p_off + tid];
                }
                __syncthreads();
                const R tau = sTau;
                if (tau == R(0)) {
                    __syncthreads();
                    continue;
                }
                if (active) {
                    DevT dot(0);
                    for (int r = 0; r < ell; ++r) {
                        dot += detail::device_conj(sV[r]) * Z[static_cast<std::size_t>(start + r) * nev + col];
                    }
                    dot *= tau;
                    for (int r = 0; r < ell; ++r) {
                        Z[static_cast<std::size_t>(start + r) * nev + col] -= sV[r] * dot;
                    }
                }
                __syncthreads();
            }
        }
    }
}

template <typename DevT, typename R, int B>
__global__ void build_wy_chase_wave_kernel(
    int n, int nev, int num_tiles, const int* tile_i, const int* tile_w,
    const DevT* pkt_base, std::size_t pkt_stride,
    const DevT* Zrow_base,
    DevT* Vc_base, DevT* Vt_base, DevT* Tt_base,
    DevT* W_base, DevT* W2_base,
    DevT** pVc, DevT** pVt, DevT** pTt, DevT** pZ, DevT** pW, DevT** pW2,
    int batchCount)
{
    constexpr int K = B;
    constexpr int Mmax = 2 * B;
    const int t = static_cast<int>(blockIdx.x);
    const int b = static_cast<int>(blockIdx.y);
    if (t >= num_tiles || b >= batchCount) return;

    __shared__ DevT sT[K * K];
    __shared__ DevT sVcur[B];
    __shared__ DevT sTmp[K];
    __shared__ R sTau;

    const int tid = static_cast<int>(threadIdx.x); // 0..31
    const int ti = tile_i[t];
    const int w = tile_w[t];
    const int s_lo = ti * K;
    const int s_hi = min(n - 3, s_lo + K - 1);
    const int s_hi_eff = min(s_hi, n - 3 - w * B);
    const int r_cnt = s_hi_eff - s_lo + 1;
    const int r0 = s_lo + 1 + w * B;

    const std::size_t gidx = static_cast<std::size_t>(b) * num_tiles + t;
    DevT* const Vc = Vc_base + gidx * (Mmax * K);
    DevT* const Vt = Vt_base + gidx * (K * Mmax);
    DevT* const Tt = Tt_base + gidx * (K * K);
    const DevT* const pkts = pkt_base + static_cast<std::size_t>(b) * pkt_stride;

    if (tid == 0) {
        pVc[gidx] = Vc;
        pVt[gidx] = Vt;
        pTt[gidx] = Tt;
        pZ[gidx] = const_cast<DevT*>(Zrow_base)
                 + static_cast<std::size_t>(b) * (static_cast<std::size_t>(n) * nev)
                 + static_cast<std::size_t>(r0) * nev;
        pW[gidx] = W_base + gidx * (static_cast<std::size_t>(nev) * K);
        pW2[gidx] = W2_base + gidx * (static_cast<std::size_t>(nev) * K);
    }

    for (int idx = tid; idx < Mmax * K; idx += B) {
        Vc[idx] = ev_make_real<DevT, R>(R(0));
        Vt[idx] = ev_make_real<DevT, R>(R(0));
    }
    for (int idx = tid; idx < K * K; idx += B) {
        sT[idx] = ev_make_real<DevT, R>(R(0));
    }
    __syncthreads();

    // Build forward compact WY Q = H_{r_cnt-1} * ... * H_0 = I - V * T * V^H
    // where H_j = H(s_hi_eff - j, w), T is lower triangular, and we store T^T in sT.
    for (int j = 0; j < r_cnt; ++j) {
        const int s = s_hi_eff - j;
        const int start = s + 1 + w * B;
        const int ell = min(B, n - start);
        const int off = start - r0;
        const std::size_t p_off = (d_chase_sweep_off(n, B, w) + static_cast<std::size_t>(s)) * B;
        if (tid == 0) {
            sTau = ev_real<DevT, R>(pkts[p_off]);
            sVcur[0] = ev_make_real<DevT, R>(R(1));
        } else if (tid < ell) {
            sVcur[tid] = pkts[p_off + tid];
        }
        __syncthreads();
        const R tau = sTau;
        if (tau == R(0)) {
            __syncthreads();
            continue;
        }
        if (tid < ell) {
            const DevT vv = sVcur[tid];
            Vc[(off + tid) + j * Mmax] = detail::device_conj(vv);
            Vt[j + (off + tid) * K] = vv;
        }
        __syncthreads();
        if (tid < j) {
            DevT dot = ev_make_real<DevT, R>(R(0));
            for (int p = 0; p < ell; ++p) {
                dot += detail::device_conj(sVcur[p]) * Vt[tid + (off + p) * K];
            }
            sTmp[tid] = dot;
        }
        __syncthreads();
        if (tid < j) {
            // T[j, c] = -tau * sum_{p=c}^{j-1} tmp[p] * T[p, c]; T_t[c, j] = T[j, c]
            DevT acc = ev_make_real<DevT, R>(R(0));
            for (int p = tid; p < j; ++p) {
                acc += sTmp[p] * sT[tid + p * K];
            }
            sT[tid + j * K] = ev_make_real<DevT, R>(-tau) * acc;
        } else if (tid == j) {
            sT[j + j * K] = ev_make_real<DevT, R>(tau);
        }
        __syncthreads();
    }

    for (int idx = tid; idx < K * K; idx += B) {
        Tt[idx] = sT[idx];
    }
}

template <typename DevT>
__global__ void fill_s4w_ptrs_kernel(
    bool conj_copy, int k, int B, int panel_idx, int n, int nev, int m, int jb,
    DevT* const* Aarray, int lda,
    DevT* T_all, std::size_t T_stride,
    DevT* U_base, DevT* W0_base, DevT* Y_base, DevT* Zrow_base,
    int batchCount,
    DevT** pVk, DevT** pVc, DevT** pTk, DevT** pY, DevT** pY2, DevT** pZ)
{
    const int b = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (b >= batchCount) return;
    DevT* const Vk = Aarray[b] + static_cast<long long>(k + B) + static_cast<long long>(k) * lda;
    pVk[b] = Vk;
    pVc[b] = conj_copy ? (U_base + static_cast<std::size_t>(b) * (static_cast<std::size_t>(n) * B)) : Vk;
    pTk[b] = T_all + static_cast<std::size_t>(b) * T_stride + static_cast<std::size_t>(panel_idx) * (B * B);
    pY[b] = Y_base + static_cast<std::size_t>(b) * (static_cast<std::size_t>(n) * nev);
    pY2[b] = W0_base + static_cast<std::size_t>(b) * (static_cast<std::size_t>(n) * B);
    pZ[b] = Zrow_base + static_cast<std::size_t>(b) * (static_cast<std::size_t>(n) * nev)
          + static_cast<std::size_t>(k + B) * nev;
    (void)m; (void)jb;
}

template <typename DevT>
__global__ void conj_copy_vk_kernel(
    int k, int B, int n, int m, int jb, DevT* const* Aarray, int lda, DevT* U_base, int batchCount)
{
    const int r = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int c = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);
    if (r >= m || c >= jb) return;
    for (int b = static_cast<int>(blockIdx.z); b < batchCount; b += static_cast<int>(gridDim.z)) {
        const DevT* const Vk = Aarray[b] + static_cast<long long>(k + B) + static_cast<long long>(k) * lda;
        DevT* const Vc = U_base + static_cast<std::size_t>(b) * (static_cast<std::size_t>(n) * B);
        Vc[static_cast<std::size_t>(r) + static_cast<std::size_t>(c) * n] =
            detail::device_conj(Vk[static_cast<long long>(r) + static_cast<long long>(c) * lda]);
    }
}

template <typename DevT>
__global__ void transpose_copy_zrow_to_Z_kernel(
    int n, int nev, const DevT* Zrow_base, DevT* const* Zarray, int ldz, int batchCount)
{
    __shared__ DevT sTile[16][17];
    const int tx = static_cast<int>(threadIdx.x);
    const int ty = static_cast<int>(threadIdx.y);
    const int c0 = static_cast<int>(blockIdx.x) * 16;
    const int r0 = static_cast<int>(blockIdx.y) * 16;
    const std::size_t stride = static_cast<std::size_t>(n) * nev;
    for (int b = static_cast<int>(blockIdx.z); b < batchCount; b += static_cast<int>(gridDim.z)) {
        const int col_in = c0 + tx;
        const int row_in = r0 + ty;
        if (col_in < nev && row_in < n) {
            sTile[ty][tx] = Zrow_base[static_cast<std::size_t>(b) * stride
                                    + static_cast<std::size_t>(row_in) * nev + col_in];
        }
        __syncthreads();
        const int row_out = r0 + tx;
        const int col_out = c0 + ty;
        if (row_out < n && col_out < nev) {
            Zarray[b][static_cast<long long>(row_out) + static_cast<long long>(col_out) * ldz] = sTile[tx][ty];
        }
        __syncthreads();
    }
}

template <typename DevT>
__global__ void transpose_zrow_to_zcol_kernel(
    int n, int nev, const DevT* Zrow_base, DevT* Zcol_base, int batchCount)
{
    const int col = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int row = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);
    if (col >= nev || row >= n) return;
    const std::size_t stride = static_cast<std::size_t>(n) * nev;
    for (int b = static_cast<int>(blockIdx.z); b < batchCount; b += static_cast<int>(gridDim.z)) {
        Zcol_base[static_cast<std::size_t>(b) * stride + static_cast<std::size_t>(col) * n + row] =
            Zrow_base[static_cast<std::size_t>(b) * stride + static_cast<std::size_t>(row) * nev + col];
    }
}

template <typename DevT>
__global__ void copy_zcol_to_Z_kernel(
    int n, int nev, const DevT* Zcol_base, DevT* const* Zarray, int ldz, int batchCount)
{
    const int row = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int col = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);
    if (row >= n || col >= nev) return;
    const std::size_t stride = static_cast<std::size_t>(n) * nev;
    for (int b = static_cast<int>(blockIdx.z); b < batchCount; b += static_cast<int>(gridDim.z)) {
        Zarray[b][static_cast<long long>(row) + static_cast<long long>(col) * ldz] =
            Zcol_base[static_cast<std::size_t>(b) * stride + static_cast<std::size_t>(col) * n + row];
    }
}

} // namespace

template <typename T>
std::size_t wy_chase_workspace_bytes(int n, int nev, int batchCount)
{
    if (n <= 64 || nev <= 0 || batchCount <= 0) return 0;
    const std::size_t b = static_cast<std::size_t>(batchCount);
    const std::size_t bb = static_cast<std::size_t>(kBandB);
    const std::size_t m_max = 2 * bb;
    const std::size_t max_tiles = (static_cast<std::size_t>(n) + 3 * bb - 1) / (3 * bb) + 1;
    const std::size_t max_tot = b * max_tiles;
    std::size_t total = 0;
    total += eig_align256(max_tot * m_max * bb * sizeof(T));                           // d_wy_Vc
    total += eig_align256(max_tot * bb * m_max * sizeof(T));                           // d_wy_Vt
    total += eig_align256(max_tot * bb * bb * sizeof(T));                              // d_wy_Tt
    total += eig_align256(max_tot * static_cast<std::size_t>(nev) * bb * sizeof(T));   // d_wy_W
    total += eig_align256(max_tot * static_cast<std::size_t>(nev) * bb * sizeof(T));   // d_wy_W2
    total += eig_align256(6 * max_tot * sizeof(void*));                                // ptr arrays
    total += eig_align256(2 * max_tiles * sizeof(int));                                // tile_i, tile_w
    return total;
}

template <typename T>
std::size_t heevd_batched_gpu_workspace_bytes(bool vectors, int n, int nev, int batchCount)
{
    using R = typename real_type<T>::type;
    if (n <= kSmallMaxN || batchCount <= 0) return 0;
    const std::size_t b = static_cast<std::size_t>(batchCount);
    const std::size_t nn = static_cast<std::size_t>(n);
    const std::size_t bb = static_cast<std::size_t>(kBandB);
    const std::size_t band_ld = 2 * bb;
    const std::size_t npanels = (nn > bb) ? ((nn - bb - 1) / bb + 1) : 0;

    std::size_t total = 0;
    total += eig_align256(b * band_ld * nn * sizeof(T));                         // d_band
    total += eig_align256(b * npanels * bb * bb * sizeof(T));                    // d_T_all
    total += eig_align256(b * nn * bb * sizeof(T));                              // d_U
    total += eig_align256(b * nn * bb * sizeof(T));                              // d_W0
    total += eig_align256(b * bb * bb * sizeof(T));                              // d_G
    total += eig_align256(b * bb * bb * sizeof(T));                              // d_C
    total += eig_align256(b * nn * sizeof(R));                                   // d_d
    total += eig_align256(b * nn * sizeof(R));                                   // d_e
    total += eig_align256(b * nn * sizeof(int));                                 // d_perm
    total += eig_align256(8 * b * sizeof(void*));                                // ptr arrays

    if (vectors && nev > 0) {
        const std::size_t n_pkts = chase_total_packets(n, kBandB);
        total += eig_align256(b * n_pkts * bb * sizeof(T));                      // d_pkts
        if constexpr (!std::is_same_v<T, R>) {
            total += eig_align256(b * nn * sizeof(T));                           // d_phase
        }
        total += eig_align256(b * nn * nn * sizeof(R));                          // d_Ztri
        total += eig_align256(b * nn * static_cast<std::size_t>(nev) * sizeof(T)); // d_Zrow
        total += eig_align256(b * nn * static_cast<std::size_t>(nev) * sizeof(T)); // d_Zcol
        const std::size_t st_bytes = stedc_batched_gpu_workspace_bytes<R>(n, batchCount);
        const std::size_t wy_bytes = wy_chase_workspace_bytes<T>(n, nev, batchCount);
        total += eig_align256(std::max(st_bytes, wy_bytes)); // d_stedc (reused as WY chase workspace)
    }
    return total;
}

template <typename T>
void heevd_batched_gpu_launch(
    const DdlaHandle_t& handle,
    bool vectors,
    bool upper,
    int n,
    int nev,
    T* const Aarray[],
    int lda,
    typename real_type<T>::type* const Warray[],
    T* const Zarray[],
    int ldz,
    int* infoArray,
    int batchCount,
    void* backend_work,
    std::size_t backend_bytes)
{
    if (n <= 0 || batchCount <= 0) return;
    using DevT = detail::DeviceScalarT<T>;
    using R = typename real_type<T>::type;
    const bool want_vecs = vectors && (nev > 0);
    auto* const stream = static_cast<gpuStream_t>(handle->stream);

    if (n == 1) {
        const unsigned gx = static_cast<unsigned>((batchCount + 255) / 256);
        eig_n1_kernel<DevT, R><<<gx, 256, 0, stream>>>(
            want_vecs,
            reinterpret_cast<DevT* const*>(Aarray),
            Warray,
            want_vecs ? reinterpret_cast<DevT* const*>(Zarray) : nullptr,
            infoArray, batchCount);
        GPU_CHECK(gpuGetLastError());
        return;
    }

    if (n <= kSmallMaxN) {
        const unsigned gx = static_cast<unsigned>(std::min(batchCount, 65535));
        small_heevd_kernel<DevT, R, kSmallMaxN><<<gx, dim3(32, 4, 1), 0, stream>>>(
            upper, want_vecs, n, nev,
            reinterpret_cast<DevT* const*>(Aarray), lda,
            Warray,
            want_vecs ? reinterpret_cast<DevT* const*>(Zarray) : nullptr, ldz,
            infoArray, batchCount);
        GPU_CHECK(gpuGetLastError());
        return;
    }

    const std::size_t b = static_cast<std::size_t>(batchCount);
    const std::size_t nn = static_cast<std::size_t>(n);
    const std::size_t bb = static_cast<std::size_t>(kBandB);
    const int band_ld = 2 * kBandB;
    const std::size_t band_stride = static_cast<std::size_t>(band_ld) * nn;
    const std::size_t npanels = (nn > bb) ? ((nn - bb - 1) / bb + 1) : 0;
    const std::size_t T_stride = npanels * bb * bb;
    const std::size_t pkt_stride = want_vecs ? (chase_total_packets(n, kBandB) * bb) : 0;

    char* cur = static_cast<char*>(backend_work);
    auto carve = [&](std::size_t bytes) -> char* {
        char* p = cur;
        cur += eig_align256(bytes);
        return p;
    };

    T* const d_band = reinterpret_cast<T*>(carve(b * band_stride * sizeof(T)));
    T* const d_T_all = reinterpret_cast<T*>(carve(b * T_stride * sizeof(T)));
    T* const d_U = reinterpret_cast<T*>(carve(b * nn * bb * sizeof(T)));
    T* const d_W0 = reinterpret_cast<T*>(carve(b * nn * bb * sizeof(T)));
    T* const d_G = reinterpret_cast<T*>(carve(b * bb * bb * sizeof(T)));
    T* const d_C = reinterpret_cast<T*>(carve(b * bb * bb * sizeof(T)));
    R* const d_d = reinterpret_cast<R*>(carve(b * nn * sizeof(R)));
    R* const d_e = reinterpret_cast<R*>(carve(b * nn * sizeof(R)));
    int* const d_perm = reinterpret_cast<int*>(carve(b * nn * sizeof(int)));
    T** const pA22 = reinterpret_cast<T**>(carve(8 * b * sizeof(void*)));
    T** const pVk = pA22 + b;
    T** const pTk = pVk + b;
    T** const pU = pTk + b;
    T** const pW0 = pU + b;
    T** const pG = pW0 + b;
    T** const pC = pG + b;
    T** const pZ = pC + b;

    T* d_pkts = nullptr;
    T* d_phase = nullptr;
    R* d_Ztri = nullptr;
    T* d_Zrow = nullptr;
    T* d_Zcol = nullptr;
    void* d_stedc = nullptr;
    std::size_t stedc_bytes = 0;
    if (want_vecs) {
        d_pkts = reinterpret_cast<T*>(carve(b * pkt_stride * sizeof(T)));
        if constexpr (!std::is_same_v<T, R>) {
            d_phase = reinterpret_cast<T*>(carve(b * nn * sizeof(T)));
        }
        d_Ztri = reinterpret_cast<R*>(carve(b * nn * nn * sizeof(R)));
        d_Zrow = reinterpret_cast<T*>(carve(b * nn * static_cast<std::size_t>(nev) * sizeof(T)));
        d_Zcol = reinterpret_cast<T*>(carve(b * nn * static_cast<std::size_t>(nev) * sizeof(T)));
        stedc_bytes = stedc_batched_gpu_workspace_bytes<R>(n, batchCount);
        const std::size_t wy_bytes = wy_chase_workspace_bytes<T>(n, nev, batchCount);
        d_stedc = carve(std::max(stedc_bytes, wy_bytes));
    }
    assert(backend_work != nullptr && static_cast<std::size_t>(cur - static_cast<char*>(backend_work)) <= backend_bytes);
    (void)backend_bytes;

    const unsigned bgrid = static_cast<unsigned>(std::min(batchCount, 65535));
    const unsigned pgrid = static_cast<unsigned>((batchCount + 255) / 256);
    const T one(1), neg_one(-1), neg_half(R(-0.5)), zero(0);

    const bool prof = (std::getenv("DDLA_EVD_PROFILE") != nullptr);
    auto stamp = [&](double& out, std::chrono::steady_clock::time_point& t_prev) {
        if (!prof) return;
        GPU_CHECK(gpuStreamSynchronize(stream));
        auto now = std::chrono::steady_clock::now();
        out = std::chrono::duration<double, std::milli>(now - t_prev).count();
        t_prev = now;
    };
    double t_s1 = 0, t_s2 = 0, t_s3 = 0, t_s4c = 0, t_s4w = 0;
    std::chrono::steady_clock::time_point t_prev;
    if (prof) { GPU_CHECK(gpuStreamSynchronize(stream)); t_prev = std::chrono::steady_clock::now(); }

    // 1. Complete full Hermitian A from uplo triangle and zero band scratch.
    hermBatched_run<DdlaBackend::GPU, T>(handle, upper ? 'U' : 'L', n, Aarray, lda, batchCount, true);
    GPU_CHECK(gpuMemsetAsync(d_band, 0, b * band_stride * sizeof(T), stream));

    // 2. Stage 1: HE2HB/SY2SB reduction (band width B = 32) using BLAS-3 gemmBatched.
    for (int k = 0; k < n; k += kBandB) {
        if (k + kBandB >= n) {
            he2hb_copy_last_diag_kernel<DevT, R, kBandB><<<bgrid, 256, 0, stream>>>(
                k, n, reinterpret_cast<DevT* const*>(Aarray), lda,
                reinterpret_cast<DevT*>(d_band), band_stride, band_ld, batchCount);
            GPU_CHECK(gpuGetLastError());
            break;
        }
        const int m = n - k - kBandB;
        const int jb = std::min(kBandB, m);
        const int panel_idx = k / kBandB;

        he2hb_panel_kernel<DevT, R, kBandB><<<bgrid, dim3(32, 8, 1), 0, stream>>>(
            k, n, panel_idx, reinterpret_cast<DevT* const*>(Aarray), lda,
            reinterpret_cast<DevT*>(d_band), band_stride, band_ld,
            reinterpret_cast<DevT*>(d_T_all), T_stride, batchCount);
        GPU_CHECK(gpuGetLastError());

        fill_stage1_ptrs_kernel<DevT><<<pgrid, 256, 0, stream>>>(
            k, kBandB, panel_idx, n, nev,
            reinterpret_cast<DevT* const*>(Aarray), lda,
            reinterpret_cast<DevT*>(d_T_all), T_stride,
            reinterpret_cast<DevT*>(d_U), reinterpret_cast<DevT*>(d_W0),
            reinterpret_cast<DevT*>(d_G), reinterpret_cast<DevT*>(d_C),
            nullptr, batchCount,
            reinterpret_cast<DevT**>(pA22), reinterpret_cast<DevT**>(pVk), reinterpret_cast<DevT**>(pTk),
            reinterpret_cast<DevT**>(pU), reinterpret_cast<DevT**>(pW0),
            reinterpret_cast<DevT**>(pG), reinterpret_cast<DevT**>(pC), nullptr);
        GPU_CHECK(gpuGetLastError());

        // U = A22 * Vk  (m x jb)
        blas_impl::gemmBatched_run<DdlaBackend::GPU, T>(
            handle, 'N', 'N', m, jb, m, one, pA22, lda, pVk, lda, zero, pU, n, batchCount);
        // W0 = U * Tk  (m x jb)
        blas_impl::gemmBatched_run<DdlaBackend::GPU, T>(
            handle, 'N', 'N', m, jb, jb, one, pU, n, pTk, kBandB, zero, pW0, n, batchCount);
        // G = Vk^H * W0  (jb x jb)
        blas_impl::gemmBatched_run<DdlaBackend::GPU, T>(
            handle, 'C', 'N', jb, jb, m, one, pVk, lda, pW0, n, zero, pG, kBandB, batchCount);
        // C = Tk^H * G  (jb x jb)
        blas_impl::gemmBatched_run<DdlaBackend::GPU, T>(
            handle, 'C', 'N', jb, jb, jb, one, pTk, kBandB, pG, kBandB, zero, pC, kBandB, batchCount);
        // W0 <- W0 - 0.5 * Vk * C
        blas_impl::gemmBatched_run<DdlaBackend::GPU, T>(
            handle, 'N', 'N', m, jb, jb, neg_half, pVk, lda, pC, kBandB, one, pW0, n, batchCount);
        // A22 <- A22 - W0 * Vk^H - Vk * W0^H
        blas_impl::gemmBatched_run<DdlaBackend::GPU, T>(
            handle, 'N', 'C', m, m, jb, neg_one, pW0, n, pVk, lda, one, pA22, lda, batchCount);
        blas_impl::gemmBatched_run<DdlaBackend::GPU, T>(
            handle, 'N', 'C', m, m, jb, neg_one, pVk, lda, pW0, n, one, pA22, lda, batchCount);
    }

    stamp(t_s1, t_prev);
    // 3. Stage 2: SB2ST/HB2ST bulge chase (multi-CTA wavefront for large n or small batch).
    constexpr bool is_complex = !std::is_same_v<T, R>;
    const unsigned gz = static_cast<unsigned>(std::min(batchCount, 32768));
    if (n >= 256 || batchCount < 32) {
        int dev = 0, sm_count = 0;
        if (gpuGetDevice(&dev) != gpuSuccess ||
            gpuDeviceGetAttribute(&sm_count, gpuDevAttrMultiProcessorCount, dev) != gpuSuccess || sm_count < 1) {
            sm_count = 1;
        }
        const int workers = std::min(n - 2, sm_count / batchCount);
        if (workers >= 2 && batchCount <= 32768) {
            if (prof) std::printf("  [s2] persistent n=%d b=%d sm=%d workers=%d\n", n, batchCount, sm_count, workers);
            GPU_CHECK(gpuMemsetAsync(d_perm, 0, b * nn * sizeof(int), stream));
            sb2st_persistent_wavefront_kernel<DevT, R, kBandB><<<dim3(workers, batchCount, 1), dim3(32, 4, 1), 0, stream>>>(
                want_vecs, n,
                reinterpret_cast<DevT*>(d_band), band_stride, band_ld,
                reinterpret_cast<DevT*>(d_pkts), pkt_stride,
                d_perm, batchCount);
            GPU_CHECK(gpuGetLastError());
        } else {
            const int tail = n - 3;
            const std::uint64_t denom = static_cast<std::uint64_t>(3 * kBandB - 1);
            const std::uint64_t last_level = 3ULL * static_cast<std::uint64_t>(tail);
            for (std::uint64_t level = 0; level <= last_level; ++level) {
                const std::uint64_t bl = static_cast<std::uint64_t>(kBandB) * level;
                const std::uint64_t num = (bl > static_cast<std::uint64_t>(tail)) ? (bl - static_cast<std::uint64_t>(tail)) : 0ULL;
                const int lo = static_cast<int>(num / denom + ((num % denom) != 0ULL));
                const int hi = std::min(tail, static_cast<int>(level / 3ULL));
                if (lo > hi) continue;
                sb2st_wavefront_step_kernel<DevT, R, kBandB><<<dim3(hi - lo + 1, gz, 1), dim3(32, 4, 1), 0, stream>>>(
                    want_vecs, n, lo, level,
                    reinterpret_cast<DevT*>(d_band), band_stride, band_ld,
                    reinterpret_cast<DevT*>(d_pkts), pkt_stride, batchCount);
            }
            GPU_CHECK(gpuGetLastError());
        }
        extract_tridiag_kernel<DevT, R><<<bgrid, 128, 0, stream>>>(
            want_vecs && is_complex, n,
            reinterpret_cast<const DevT*>(d_band), band_stride, band_ld,
            d_d, d_e, reinterpret_cast<DevT*>(d_phase), batchCount);
        GPU_CHECK(gpuGetLastError());
    } else {
        sb2st_batched_kernel<DevT, R, kBandB><<<bgrid, dim3(32, 4, 1), 0, stream>>>(
            want_vecs, want_vecs && is_complex, n,
            reinterpret_cast<DevT*>(d_band), band_stride, band_ld,
            reinterpret_cast<DevT*>(d_pkts), pkt_stride,
            d_d, d_e, reinterpret_cast<DevT*>(d_phase), batchCount);
        GPU_CHECK(gpuGetLastError());
    }
    stamp(t_s2, t_prev);

    // 4. Stage 3: batched real symmetric tridiagonal eigensolver (Cuppen D&C for vectors, steqr for values-only).
    if (want_vecs) {
        stedc_batched_gpu_launch<R>(
            handle, n, nev, d_d, d_e, d_Ztri, reinterpret_cast<R*>(d_Zrow), Warray, d_perm, infoArray, batchCount, d_stedc, stedc_bytes);
    } else {
        steqr_batched_kernel<R><<<bgrid, kSteqrBlock, 0, stream>>>(
            false, n, d_d, d_e, nullptr, Warray, d_perm, infoArray, batchCount);
        GPU_CHECK(gpuGetLastError());
    }
    stamp(t_s3, t_prev);

    if (!want_vecs) {
        if (prof) std::printf("  [prof] n=%d nev=%d b=%d S1=%.2f S2=%.2f S3=%.2f\n", n, nev, batchCount, t_s1, t_s2, t_s3);
        return;
    }

    // 5. Stage 4: nev-aware back-transform (chase reflectors + reverse compact-WY gemmBatched).
    pack_zrow_kernel<DevT, R><<<dim3((nev + 15) / 16, (n + 15) / 16, gz), dim3(16, 16, 1), 0, stream>>>(
        n, nev, d_Ztri, reinterpret_cast<const DevT*>(d_phase), d_perm,
        reinterpret_cast<DevT*>(d_Zrow), batchCount);
    GPU_CHECK(gpuGetLastError());

    if (n <= 64) {
        apply_chase_batched_kernel<DevT, R, kBandB><<<dim3((nev + 63) / 64, gz, 1), 64, 0, stream>>>(
            n, nev, reinterpret_cast<const DevT*>(d_pkts), pkt_stride,
            reinterpret_cast<DevT*>(d_Zrow), batchCount);
        GPU_CHECK(gpuGetLastError());
    } else {
        // Wavefront compact-WY gemmBatched chase: group K=B=32 consecutive stages per tile,
        // execute waves d = w - 2*i ascending (disjoint row ranges >= 33 rows apart!).
        constexpr int K = kBandB;
        constexpr int Mmax = 2 * kBandB;
        const std::size_t max_tiles = (nn + 3 * bb - 1) / (3 * bb) + 1;
        const std::size_t max_tot = b * max_tiles;

        char* wcur = static_cast<char*>(d_stedc);
        auto wcarve = [&](std::size_t bytes) -> char* {
            char* p = wcur;
            wcur += eig_align256(bytes);
            return p;
        };
        DevT* const d_wy_Vc = reinterpret_cast<DevT*>(wcarve(max_tot * Mmax * K * sizeof(DevT)));
        DevT* const d_wy_Vt = reinterpret_cast<DevT*>(wcarve(max_tot * K * Mmax * sizeof(DevT)));
        DevT* const d_wy_Tt = reinterpret_cast<DevT*>(wcarve(max_tot * K * K * sizeof(DevT)));
        DevT* const d_wy_W = reinterpret_cast<DevT*>(wcarve(max_tot * static_cast<std::size_t>(nev) * K * sizeof(DevT)));
        DevT* const d_wy_W2 = reinterpret_cast<DevT*>(wcarve(max_tot * static_cast<std::size_t>(nev) * K * sizeof(DevT)));
        DevT** const pVc = reinterpret_cast<DevT**>(wcarve(6 * max_tot * sizeof(void*)));
        DevT** const pVt = pVc + max_tot;
        DevT** const pTt = pVt + max_tot;
        DevT** const pZwy = pTt + max_tot;
        DevT** const pW = pZwy + max_tot;
        DevT** const pW2 = pW + max_tot;
        int* const d_ti = reinterpret_cast<int*>(wcarve(2 * max_tiles * sizeof(int)));
        int* const d_tw = d_ti + max_tiles;

        constexpr int kMaxWaveTiles = 2048; // supports n up to 65536
        const int nblk = (n - 3 + K) / K;
        if (nblk > kMaxWaveTiles) {
            throw std::invalid_argument("heevdBatched: n exceeds supported wave tile capacity");
        }
        const int d_min = -2 * (nblk - 1);
        const int d_max = (n - 3) / kBandB;
        int h_ti[kMaxWaveTiles], h_tw[kMaxWaveTiles];
        struct TileInfo { int i, w, m; };
        TileInfo tiles[kMaxWaveTiles];
        for (int wave = d_min; wave <= d_max; ++wave) {
            // Collect all valid tiles (i, w) with w - 2*i == wave, split by exact m_tile so Z reads/writes never cross n.
            int n_tiles = 0;
            for (int i = 0; i < nblk; ++i) {
                const int w = wave + 2 * i;
                if (w < 0) continue;
                const int s_lo = i * K;
                const int s_hi = std::min(n - 3, s_lo + K - 1);
                const int s_hi_eff = std::min(s_hi, n - 3 - w * kBandB);
                if (s_hi_eff < s_lo) continue;
                const int r0 = s_lo + 1 + w * kBandB;
                const int r_end = std::min(n, s_hi_eff + 1 + (w + 1) * kBandB);
                tiles[n_tiles++] = {i, w, r_end - r0};
            }
            if (n_tiles == 0) continue;
            // Group by uniform m (typically 1 group of m=63 + at most 1 tail tile).
            std::sort(tiles, tiles + n_tiles, [](const TileInfo& a, const TileInfo& b) { return a.m > b.m; });
            int pos = 0;
            while (pos < n_tiles) {
                const int m_tile = tiles[pos].m;
                int end = pos + 1;
                while (end < n_tiles && tiles[end].m == m_tile) ++end;
                const int nt_grp = end - pos;
                for (int q = 0; q < nt_grp; ++q) { h_ti[q] = tiles[pos + q].i; h_tw[q] = tiles[pos + q].w; }
                GPU_CHECK(gpuMemcpyAsync(d_ti, h_ti, nt_grp * sizeof(int), gpuMemcpyHostToDevice, stream));
                GPU_CHECK(gpuMemcpyAsync(d_tw, h_tw, nt_grp * sizeof(int), gpuMemcpyHostToDevice, stream));

                build_wy_chase_wave_kernel<DevT, R, kBandB><<<dim3(nt_grp, gz, 1), kBandB, 0, stream>>>(
                    n, nev, nt_grp, d_ti, d_tw,
                    reinterpret_cast<const DevT*>(d_pkts), pkt_stride,
                    reinterpret_cast<const DevT*>(d_Zrow),
                    d_wy_Vc, d_wy_Vt, d_wy_Tt, d_wy_W, d_wy_W2,
                    pVc, pVt, pTt, pZwy, pW, pW2, batchCount);
                GPU_CHECK(gpuGetLastError());

                const int tot = nt_grp * batchCount;
                // Z_sub^T (nev x m_tile, ld=nev) -= (Z_sub^T * conj(V)) * T^T * V^T
                blas_impl::gemmBatched_run<DdlaBackend::GPU, T>(
                    handle, 'N', 'N', nev, K, m_tile, one,
                    reinterpret_cast<T* const*>(pZwy), nev,
                    reinterpret_cast<T* const*>(pVc), Mmax,
                    zero, reinterpret_cast<T* const*>(pW), nev, tot);
                blas_impl::gemmBatched_run<DdlaBackend::GPU, T>(
                    handle, 'N', 'N', nev, K, K, one,
                    reinterpret_cast<T* const*>(pW), nev,
                    reinterpret_cast<T* const*>(pTt), K,
                    zero, reinterpret_cast<T* const*>(pW2), nev, tot);
                blas_impl::gemmBatched_run<DdlaBackend::GPU, T>(
                    handle, 'N', 'N', nev, m_tile, K, neg_one,
                    reinterpret_cast<T* const*>(pW2), nev,
                    reinterpret_cast<T* const*>(pVt), K,
                    one, reinterpret_cast<T* const*>(pZwy), nev, tot);
                pos = end;
            }
        }
    }

    stamp(t_s4c, t_prev);

    // Apply Stage 1 reverse compact-WY directly on d_Zrow (row-major n x nev = col-major nev x n, ld=nev):
    // Z_sub^T -= ((Z_sub^T * conj(Vk)) * Tk^T) * Vk^T — avoids complex ('C','N') ZgemmBatched and full Z transpose!
    if (n > kBandB) {
        const int last_k = ((n - kBandB - 1) / kBandB) * kBandB;
        for (int k = last_k; k >= 0; k -= kBandB) {
            const int m = n - k - kBandB;
            const int jb = std::min(kBandB, m);
            const int panel_idx = k / kBandB;

            fill_s4w_ptrs_kernel<DevT><<<pgrid, 256, 0, stream>>>(
                is_complex, k, kBandB, panel_idx, n, nev, m, jb,
                reinterpret_cast<DevT* const*>(Aarray), lda,
                reinterpret_cast<DevT*>(d_T_all), T_stride,
                reinterpret_cast<DevT*>(d_U), reinterpret_cast<DevT*>(d_W0),
                reinterpret_cast<DevT*>(d_Zcol), reinterpret_cast<DevT*>(d_Zrow),
                batchCount,
                reinterpret_cast<DevT**>(pVk), reinterpret_cast<DevT**>(pA22),
                reinterpret_cast<DevT**>(pTk), reinterpret_cast<DevT**>(pU),
                reinterpret_cast<DevT**>(pW0), reinterpret_cast<DevT**>(pZ));
            GPU_CHECK(gpuGetLastError());

            if constexpr (is_complex) {
                conj_copy_vk_kernel<DevT><<<dim3((m + 31) / 32, (jb + 7) / 8, gz), dim3(32, 8, 1), 0, stream>>>(
                    k, kBandB, n, m, jb, reinterpret_cast<DevT* const*>(Aarray), lda,
                    reinterpret_cast<DevT*>(d_U), batchCount);
                GPU_CHECK(gpuGetLastError());
            }

            const int ld_vc = is_complex ? n : lda;
            // Reuse pA22 as pVc, pU as pY (d_Zcol), pW0 as pY2 (d_W0).
            blas_impl::gemmBatched_run<DdlaBackend::GPU, T>(
                handle, 'N', 'N', nev, jb, m, one, pZ, nev, pA22, ld_vc, zero, pU, nev, batchCount);
            blas_impl::gemmBatched_run<DdlaBackend::GPU, T>(
                handle, 'N', 'T', nev, jb, jb, one, pU, nev, pTk, kBandB, zero, pW0, nev, batchCount);
            blas_impl::gemmBatched_run<DdlaBackend::GPU, T>(
                handle, 'N', 'T', nev, m, jb, neg_one, pW0, nev, pVk, lda, one, pZ, nev, batchCount);
        }
    }

    transpose_copy_zrow_to_Z_kernel<DevT><<<dim3((nev + 15) / 16, (n + 15) / 16, gz), dim3(16, 16, 1), 0, stream>>>(
        n, nev, reinterpret_cast<const DevT*>(d_Zrow), reinterpret_cast<DevT* const*>(Zarray), ldz, batchCount);
    GPU_CHECK(gpuGetLastError());
    stamp(t_s4w, t_prev);
    if (prof) {
        std::printf("  [prof] n=%d nev=%d b=%d S1=%.2f S2=%.2f S3=%.2f S4c=%.2f S4w=%.2f\n",
                    n, nev, batchCount, t_s1, t_s2, t_s3, t_s4c, t_s4w);
        std::fflush(stdout);
    }
}

// ---------------------------------------------------------------------------
// One-stage blocked SYTRD/HETRD + STEDC + reverse compact-WY ORMTR/UNMTR
// ---------------------------------------------------------------------------
constexpr int kMaxCoopSlots = 128;
constexpr int kCoopLDS = 1024;

// Multi-CTA cooperative panel kernel using only the lower triangle of A_trail
// (half the memory traffic of full-matrix GEMV, coalesced column-major).
// When tiles == 1, no global barriers are issued.
template <typename DevT, typename R, int B>
__global__ void __launch_bounds__(256) hetrd_panel_coop_kernel(
    int k, int n, int jb, int tiles,
    DevT* const* Aarray, int lda,
    DevT* W_base,
    R* d_base, R* e_base, R* tau_base, DevT* phase_base,
    DevT* dvw_base, DevT* g_base, int* bar_base,
    int batchCount)
{
    const int lane = static_cast<int>(threadIdx.x); // 0..31
    const int warp = static_cast<int>(threadIdx.y); // 0..7
    const int lid = warp * 32 + lane;
    constexpr int nt = 256;
    const long long ld = static_cast<long long>(lda);
    const int tid_cta = static_cast<int>(blockIdx.x);

    __shared__ R sRedR[8];
    __shared__ DevT sRedD[8];
    __shared__ R sScale, sNorm2, sTauCur;
    __shared__ DevT sAlpha, sU0;
    __shared__ DevT sVc[B];
    __shared__ DevT sWc[B];
    __shared__ DevT sG1[B];
    __shared__ DevT sG2[B];
    __shared__ DevT sVtile[256];
    __shared__ DevT sYred[8][32];

    for (int b = static_cast<int>(blockIdx.y); b < batchCount; b += static_cast<int>(gridDim.y)) {
        DevT* const A = Aarray[b];
        DevT* const W = W_base + static_cast<std::size_t>(b) * (static_cast<std::size_t>(n) * B);
        R* const d = d_base + static_cast<std::size_t>(b) * n;
        R* const e = e_base + static_cast<std::size_t>(b) * n;
        R* const tau_arr = tau_base + static_cast<std::size_t>(b) * n;
        DevT* const phase = phase_base ? (phase_base + static_cast<std::size_t>(b) * n) : nullptr;
        DevT* const dvw_slot = dvw_base ? (dvw_base + static_cast<std::size_t>(b) * tiles) : nullptr;
        DevT* const g_buf = g_base ? (g_base + static_cast<std::size_t>(b) * (2 * B)) : nullptr;
        int* const bar = bar_base ? (bar_base + static_cast<std::size_t>(b) * 2) : nullptr;

        int local_sense = 1;
        if (tiles > 1) {
            if (lid == 0) sScale = R(acq_load_agent(&bar[1])); // stash sense temporarily
            __syncthreads();
            local_sense = 1 - static_cast<int>(sScale);
            __syncthreads();
        }
        auto coop_barrier = [&]() {
            __syncthreads();
            if (tiles <= 1) return;
            if (lid == 0) {
                const int s = local_sense;
                if (acq_rel_add_agent(&bar[0], 1) == tiles - 1) {
                    bar[0] = 0;
                    rel_store_agent(&bar[1], s);
                } else {
                    while (acq_load_agent(&bar[1]) != s) {
#if defined(DDLA_USE_HIP)
                        __builtin_amdgcn_s_sleep(1);
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
                        __nanosleep(64);
#endif
                    }
                }
            }
            __syncthreads();
            local_sense = 1 - local_sense;
        };

        if (k == 0 && phase && tid_cta == 0 && lid == 0) {
            phase[0] = ev_make_real<DevT, R>(R(1));
        }

        for (int j = 0; j < jb; ++j) {
            const int col = k + j;
            const int row0 = col + 1;
            const int len = n - row0;
            DevT* const colj = A + static_cast<long long>(row0) + static_cast<long long>(col) * ld;

            // Step 1 (CTA 0): update A[col:n, col], generate Householder v_j & tau_j, compute g1/g2.
            if (tid_cta == 0) {
                if (j > 0) {
                    if (lid < j) {
                        sVc[lid] = detail::device_conj(A[static_cast<long long>(col) + static_cast<long long>(k + lid) * ld]);
                        sWc[lid] = detail::device_conj(W[static_cast<std::size_t>(col) + static_cast<std::size_t>(lid) * n]);
                    }
                    __syncthreads();
                    for (int r = col + lid; r < n; r += nt) {
                        DevT acc = A[static_cast<long long>(r) + static_cast<long long>(col) * ld];
                        for (int p = 0; p < j; ++p) {
                            acc -= A[static_cast<long long>(r) + static_cast<long long>(k + p) * ld] * sWc[p]
                                 + W[static_cast<std::size_t>(r) + static_cast<std::size_t>(p) * n] * sVc[p];
                        }
                        if (r == col) acc = ev_make_real<DevT, R>(ev_real<DevT, R>(acc));
                        A[static_cast<long long>(r) + static_cast<long long>(col) * ld] = acc;
                    }
                    __syncthreads();
                }

                if (lid == 0) {
                    d[col] = ev_real<DevT, R>(A[static_cast<long long>(col) + static_cast<long long>(col) * ld]);
                }

                if (len == 1) {
                    if (lid == 0) {
                        const DevT eraw = colj[0];
                        if constexpr (std::is_same_v<DevT, R>) {
                            e[col] = eraw;
                        } else {
                            e[col] = ev_abs<DevT, R>(eraw);
                            if (phase) phase[col + 1] = ev_unit_phase<DevT, R>(eraw) * phase[col];
                        }
                        sTauCur = R(0);
                        tau_arr[col] = R(0);
                        colj[0] = ev_make_real<DevT, R>(R(1));
                        W[static_cast<std::size_t>(row0) + static_cast<std::size_t>(j) * n] = ev_make_real<DevT, R>(R(0));
                    }
                    __syncthreads();
                } else {
                    R my_max = R(0);
                    for (int r = lid; r < len; r += nt) my_max = fmax(my_max, ev_scale<DevT, R>(colj[r]));
                    my_max = warp_allmax_real<R>(my_max);
                    if (lane == 0) sRedR[warp] = my_max;
                    __syncthreads();
                    if (lid == 0) {
                        R mx = R(0);
                        for (int w = 0; w < 8; ++w) mx = fmax(mx, sRedR[w]);
                        sScale = mx;
                    }
                    __syncthreads();

                    if (sScale == R(0)) {
                        if (lid == 0) {
                            sTauCur = R(0);
                            tau_arr[col] = R(0);
                            e[col] = R(0);
                            if (phase) phase[col + 1] = phase[col];
                            colj[0] = ev_make_real<DevT, R>(R(1));
                        }
                        for (int r = lid; r < len; r += nt) {
                            if (r > 0) colj[r] = ev_make_real<DevT, R>(R(0));
                            W[static_cast<std::size_t>(row0 + r) + static_cast<std::size_t>(j) * n] = ev_make_real<DevT, R>(R(0));
                        }
                        __syncthreads();
                    } else {
                        const R inv_sc = R(1) / sScale;
                        R my_n2 = R(0);
                        for (int r = lid; r < len; r += nt) my_n2 += ev_abs_sq<DevT, R>(colj[r] * inv_sc);
                        my_n2 = warp_allsum_real<R>(my_n2);
                        if (lane == 0) sRedR[warp] = my_n2;
                        __syncthreads();
                        if (lid == 0) {
                            R n2 = R(0);
                            for (int w = 0; w < 8; ++w) n2 += sRedR[w];
                            sNorm2 = n2;
                            const DevT x0 = colj[0] * inv_sc;
                            const DevT alpha = -ev_unit_phase<DevT, R>(x0) * sqrt(n2);
                            sAlpha = alpha;
                            sU0 = x0 - alpha;
                            const DevT eraw = alpha * sScale;
                            if constexpr (std::is_same_v<DevT, R>) {
                                e[col] = eraw;
                            } else {
                                e[col] = ev_abs<DevT, R>(eraw);
                                if (phase) phase[col + 1] = ev_unit_phase<DevT, R>(eraw) * phase[col];
                            }
                        }
                        __syncthreads();

                        const DevT u0_inv = ev_make_real<DevT, R>(R(1)) / sU0;
                        R my_vn2 = R(0);
                        for (int r = lid; r < len; r += nt) {
                            const DevT vn = (r == 0) ? ev_make_real<DevT, R>(R(1)) : ((colj[r] * inv_sc) * u0_inv);
                            colj[r] = vn;
                            my_vn2 += ev_abs_sq<DevT, R>(vn);
                        }
                        my_vn2 = warp_allsum_real<R>(my_vn2);
                        if (lane == 0) sRedR[warp] = my_vn2;
                        __syncthreads();
                        if (lid == 0) {
                            R vn2 = R(0);
                            for (int w = 0; w < 8; ++w) vn2 += sRedR[w];
                            sTauCur = R(2) / vn2;
                            tau_arr[col] = sTauCur;
                        }
                        __syncthreads();

                        if (j > 0) {
                            for (int p = warp; p < j; p += 8) {
                                DevT g1 = ev_make_real<DevT, R>(R(0));
                                DevT g2 = ev_make_real<DevT, R>(R(0));
                                for (int r = lane; r < len; r += 32) {
                                    const DevT vr = colj[r];
                                    g1 += detail::device_conj(W[static_cast<std::size_t>(row0 + r) + static_cast<std::size_t>(p) * n]) * vr;
                                    g2 += detail::device_conj(A[static_cast<long long>(row0 + r) + static_cast<long long>(k + p) * ld]) * vr;
                                }
                                g1 = warp_allsum_dev<DevT, R>(g1);
                                g2 = warp_allsum_dev<DevT, R>(g2);
                                if (lane == 0) {
                                    sG1[p] = g1;
                                    sG2[p] = g2;
                                    if (tiles > 1) {
                                        g_buf[p] = g1;
                                        g_buf[B + p] = g2;
                                    }
                                }
                            }
                            __syncthreads();
                        }
                    }
                }
            }

            coop_barrier();
            if (tiles > 1) {
                if (lid == 0) sTauCur = tau_arr[col];
                __syncthreads();
            }
            const R tau = sTauCur;
            if (tau == R(0)) continue;

            if (tiles > 1 && j > 0) {
                if (lid < j) {
                    sG1[lid] = g_buf[lid];
                    sG2[lid] = g_buf[B + lid];
                }
                __syncthreads();
            }

            // Step 2+3 (all tiles): balanced contiguous row slice, fused with prior-panel update & tau scale.
            // Use direct 1-row/thread GEMV when the slice fills the CTA (>= 224 rows) to avoid K-split LDS/barrier overhead;
            // use 8-warp K-split 32-row chunks for smaller slices so all 256 threads stay busy.
            const int r_lo = (tid_cta * len) / tiles;
            const int r_hi = ((tid_cta + 1) * len) / tiles;
            const int my_len = r_hi - r_lo;
            DevT my_vw = ev_make_real<DevT, R>(R(0));
            if (my_len >= 224) {
                for (int r_base = r_lo; r_base < r_hi; r_base += nt) {
                    const int r = r_base + lid;
                    DevT y = ev_make_real<DevT, R>(R(0));
                    for (int c0 = 0; c0 < len; c0 += 256) {
                        if (c0 + lid < len) sVtile[lid] = colj[c0 + lid];
                        __syncthreads();
                        if (r < r_hi) {
                            const int cend = min(256, len - c0);
                            const DevT* a_ptr = A + static_cast<long long>(row0 + r) + static_cast<long long>(row0 + c0) * ld;
                            for (int cc = 0; cc < cend; ++cc, a_ptr += ld) {
                                y += (*a_ptr) * sVtile[cc];
                            }
                        }
                        __syncthreads();
                    }
                    if (r < r_hi) {
                        for (int p = 0; p < j; ++p) {
                            y -= A[static_cast<long long>(row0 + r) + static_cast<long long>(k + p) * ld] * sG1[p]
                               + W[static_cast<std::size_t>(row0 + r) + static_cast<std::size_t>(p) * n] * sG2[p];
                        }
                        y = y * tau;
                        W[static_cast<std::size_t>(row0 + r) + static_cast<std::size_t>(j) * n] = y;
                        my_vw += detail::device_conj(colj[r]) * y;
                    }
                }
                my_vw = warp_allsum_dev<DevT, R>(my_vw);
                if (lane == 0) sRedD[warp] = my_vw;
                __syncthreads();
                if (lid == 0) {
                    DevT dvw = ev_make_real<DevT, R>(R(0));
                    for (int w = 0; w < 8; ++w) dvw += sRedD[w];
                    if (tiles == 1) {
                        sScale = -R(0.5) * tau * ev_real<DevT, R>(dvw);
                    } else {
                        dvw_slot[tid_cta] = dvw;
                    }
                }
            } else {
                for (int r_blk = r_lo; r_blk < r_hi; r_blk += 32) {
                    const int r = r_blk + lane;
                    DevT y = ev_make_real<DevT, R>(R(0));
                    for (int c0 = 0; c0 < len; c0 += 256) {
                        if (c0 + lid < len) sVtile[lid] = colj[c0 + lid];
                        __syncthreads();
                        const int cend = min(256, len - c0);
                        const int c_start = warp * 32;
                        const int c_end = min(cend, c_start + 32);
                        if (r < r_hi && c_start < c_end) {
                            const DevT* a_ptr = A + static_cast<long long>(row0 + r) + static_cast<long long>(row0 + c0 + c_start) * ld;
                            for (int cc = c_start; cc < c_end; ++cc, a_ptr += ld) {
                                y += (*a_ptr) * sVtile[cc];
                            }
                        }
                        __syncthreads();
                    }
                    sYred[warp][lane] = y;
                    __syncthreads();
                    if (warp == 0 && r < r_hi) {
                        DevT wv = sYred[0][lane];
                        #pragma unroll
                        for (int w = 1; w < 8; ++w) wv += sYred[w][lane];
                        for (int p = 0; p < j; ++p) {
                            wv -= A[static_cast<long long>(row0 + r) + static_cast<long long>(k + p) * ld] * sG1[p]
                                + W[static_cast<std::size_t>(row0 + r) + static_cast<std::size_t>(p) * n] * sG2[p];
                        }
                        wv = wv * tau;
                        W[static_cast<std::size_t>(row0 + r) + static_cast<std::size_t>(j) * n] = wv;
                        my_vw += detail::device_conj(colj[r]) * wv;
                    }
                    __syncthreads();
                }
                if (warp == 0) {
                    my_vw = warp_allsum_dev<DevT, R>(my_vw);
                    if (lane == 0) {
                        if (tiles == 1) {
                            sScale = -R(0.5) * tau * ev_real<DevT, R>(my_vw);
                        } else {
                            dvw_slot[tid_cta] = my_vw;
                        }
                    }
                }
            }
            coop_barrier();

            if (tiles > 1) {
                if (lid == 0) {
                    DevT dvw = ev_make_real<DevT, R>(R(0));
                    for (int t = 0; t < tiles; ++t) dvw += dvw_slot[t];
                    sScale = -R(0.5) * tau * ev_real<DevT, R>(dvw);
                }
                __syncthreads();
            }
            const R corr = sScale;
            for (int r = r_lo + lid; r < r_hi; r += nt) {
                W[static_cast<std::size_t>(row0 + r) + static_cast<std::size_t>(j) * n] += colj[r] * corr;
            }
            coop_barrier();
        }
    }
}

template <typename DevT, typename R, int B>
__global__ void hetrd_panel_kernel(
    int k, int n, int jb,
    DevT* const* Aarray, int lda,
    DevT* W_base,
    R* d_base, R* e_base, R* tau_base, DevT* phase_base,
    int batchCount)
{
    const int lane = static_cast<int>(threadIdx.x); // 0..31
    const int warp = static_cast<int>(threadIdx.y); // 0..7
    const int lid = warp * 32 + lane;
    const int nt = 256;
    const long long ld = static_cast<long long>(lda);
    constexpr int TILE = 256;

    __shared__ R sRedR[8];
    __shared__ DevT sRedD[8];
    __shared__ R sScale, sNorm2, sTauCur;
    __shared__ DevT sAlpha, sU0;
    __shared__ DevT sVc[B];
    __shared__ DevT sWc[B];
    __shared__ DevT sG1[B];
    __shared__ DevT sG2[B];
    __shared__ DevT sVtile[TILE];

    for (int b = static_cast<int>(blockIdx.x); b < batchCount; b += static_cast<int>(gridDim.x)) {
        DevT* const A = Aarray[b];
        DevT* const W = W_base + static_cast<std::size_t>(b) * (static_cast<std::size_t>(n) * B);
        R* const d = d_base + static_cast<std::size_t>(b) * n;
        R* const e = e_base + static_cast<std::size_t>(b) * n;
        R* const tau_arr = tau_base + static_cast<std::size_t>(b) * n;
        DevT* const phase = phase_base ? (phase_base + static_cast<std::size_t>(b) * n) : nullptr;

        if (k == 0 && phase && lid == 0) {
            phase[0] = ev_make_real<DevT, R>(R(1));
        }

        for (int j = 0; j < jb; ++j) {
            const int col = k + j;
            const int row0 = col + 1;
            const int len = n - row0;
            DevT* const colj = A + static_cast<long long>(row0) + static_cast<long long>(col) * ld;

            // 1. Apply previous j rank-2 updates from this panel to column A[col:n, col].
            if (j > 0) {
                if (lid < j) {
                    sVc[lid] = detail::device_conj(A[static_cast<long long>(col) + static_cast<long long>(k + lid) * ld]);
                    sWc[lid] = detail::device_conj(W[static_cast<std::size_t>(col) + static_cast<std::size_t>(lid) * n]);
                }
                __syncthreads();
                for (int r = col + lid; r < n; r += nt) {
                    DevT acc = A[static_cast<long long>(r) + static_cast<long long>(col) * ld];
                    for (int p = 0; p < j; ++p) {
                        acc -= A[static_cast<long long>(r) + static_cast<long long>(k + p) * ld] * sWc[p]
                             + W[static_cast<std::size_t>(r) + static_cast<std::size_t>(p) * n] * sVc[p];
                    }
                    if (r == col) acc = ev_make_real<DevT, R>(ev_real<DevT, R>(acc));
                    A[static_cast<long long>(r) + static_cast<long long>(col) * ld] = acc;
                }
                __syncthreads();
            }

            if (lid == 0) {
                d[col] = ev_real<DevT, R>(A[static_cast<long long>(col) + static_cast<long long>(col) * ld]);
            }

            // 2. Generate Householder reflector on A[row0:n, col] (length len >= 1).
            if (len == 1) {
                if (lid == 0) {
                    const DevT eraw = colj[0];
                    if constexpr (std::is_same_v<DevT, R>) {
                        e[col] = eraw;
                    } else {
                        e[col] = ev_abs<DevT, R>(eraw);
                        if (phase) phase[col + 1] = ev_unit_phase<DevT, R>(eraw) * phase[col];
                    }
                    tau_arr[col] = R(0);
                    colj[0] = ev_make_real<DevT, R>(R(1));
                    W[static_cast<std::size_t>(row0) + static_cast<std::size_t>(j) * n] = ev_make_real<DevT, R>(R(0));
                }
                __syncthreads();
                continue;
            }

            R my_max = R(0);
            for (int r = lid; r < len; r += nt) my_max = fmax(my_max, ev_scale<DevT, R>(colj[r]));
            my_max = warp_allmax_real<R>(my_max);
            if (lane == 0) sRedR[warp] = my_max;
            __syncthreads();
            if (lid == 0) {
                R mx = R(0);
                for (int w = 0; w < 8; ++w) mx = fmax(mx, sRedR[w]);
                sScale = mx;
            }
            __syncthreads();

            if (sScale == R(0)) {
                if (lid == 0) {
                    sTauCur = R(0);
                    tau_arr[col] = R(0);
                    e[col] = R(0);
                    if (phase) phase[col + 1] = phase[col];
                    colj[0] = ev_make_real<DevT, R>(R(1));
                }
                for (int r = lid; r < len; r += nt) {
                    if (r > 0) colj[r] = ev_make_real<DevT, R>(R(0));
                    W[static_cast<std::size_t>(row0 + r) + static_cast<std::size_t>(j) * n] = ev_make_real<DevT, R>(R(0));
                }
                __syncthreads();
                continue;
            }

            const R inv_sc = R(1) / sScale;
            R my_n2 = R(0);
            for (int r = lid; r < len; r += nt) {
                my_n2 += ev_abs_sq<DevT, R>(colj[r] * inv_sc);
            }
            my_n2 = warp_allsum_real<R>(my_n2);
            if (lane == 0) sRedR[warp] = my_n2;
            __syncthreads();
            if (lid == 0) {
                R n2 = R(0);
                for (int w = 0; w < 8; ++w) n2 += sRedR[w];
                sNorm2 = n2;
                const DevT x0 = colj[0] * inv_sc;
                const DevT alpha = -ev_unit_phase<DevT, R>(x0) * sqrt(n2);
                sAlpha = alpha;
                sU0 = x0 - alpha;
                const DevT eraw = alpha * sScale;
                if constexpr (std::is_same_v<DevT, R>) {
                    e[col] = eraw;
                } else {
                    e[col] = ev_abs<DevT, R>(eraw);
                    if (phase) phase[col + 1] = ev_unit_phase<DevT, R>(eraw) * phase[col];
                }
            }
            __syncthreads();

            const DevT u0_inv = ev_make_real<DevT, R>(R(1)) / sU0;
            R my_vn2 = R(0);
            for (int r = lid; r < len; r += nt) {
                const DevT vn = (r == 0) ? ev_make_real<DevT, R>(R(1)) : ((colj[r] * inv_sc) * u0_inv);
                colj[r] = vn;
                my_vn2 += ev_abs_sq<DevT, R>(vn);
            }
            my_vn2 = warp_allsum_real<R>(my_vn2);
            if (lane == 0) sRedR[warp] = my_vn2;
            __syncthreads();
            if (lid == 0) {
                R vn2 = R(0);
                for (int w = 0; w < 8; ++w) vn2 += sRedR[w];
                sTauCur = R(2) / vn2;
                tau_arr[col] = sTauCur;
            }
            __syncthreads();

            // 3. w_j = A[row0:n, row0:n] * v_j (coalesced column-major GEMV, TILE=256 in LDS).
            const R tau = sTauCur;
            for (int r_base = 0; r_base < len; r_base += nt) {
                const int r = r_base + lid;
                DevT y = ev_make_real<DevT, R>(R(0));
                for (int c0 = 0; c0 < len; c0 += TILE) {
                    if (c0 + lid < len) sVtile[lid] = colj[c0 + lid];
                    __syncthreads();
                    if (r < len) {
                        const int cend = min(TILE, len - c0);
                        const DevT* a_ptr = A + static_cast<long long>(row0 + r) + static_cast<long long>(row0 + c0) * ld;
                        for (int cc = 0; cc < cend; ++cc) {
                            y += a_ptr[static_cast<long long>(cc) * ld] * sVtile[cc];
                        }
                    }
                    __syncthreads();
                }
                if (r < len) {
                    W[static_cast<std::size_t>(row0 + r) + static_cast<std::size_t>(j) * n] = y;
                }
            }
            __syncthreads();

            // Subtract prior panel updates: w_j -= V*(W^H*v_j) + W*(V^H*v_j).
            if (j > 0) {
                for (int p = warp; p < j; p += 8) {
                    DevT g1 = ev_make_real<DevT, R>(R(0));
                    DevT g2 = ev_make_real<DevT, R>(R(0));
                    for (int r = lane; r < len; r += 32) {
                        const DevT vr = colj[r];
                        g1 += detail::device_conj(W[static_cast<std::size_t>(row0 + r) + static_cast<std::size_t>(p) * n]) * vr;
                        g2 += detail::device_conj(A[static_cast<long long>(row0 + r) + static_cast<long long>(k + p) * ld]) * vr;
                    }
                    g1 = warp_allsum_dev<DevT, R>(g1);
                    g2 = warp_allsum_dev<DevT, R>(g2);
                    if (lane == 0) { sG1[p] = g1; sG2[p] = g2; }
                }
                __syncthreads();
            }

            DevT my_vw = ev_make_real<DevT, R>(R(0));
            for (int r = lid; r < len; r += nt) {
                DevT wv = W[static_cast<std::size_t>(row0 + r) + static_cast<std::size_t>(j) * n];
                for (int p = 0; p < j; ++p) {
                    wv -= A[static_cast<long long>(row0 + r) + static_cast<long long>(k + p) * ld] * sG1[p]
                        + W[static_cast<std::size_t>(row0 + r) + static_cast<std::size_t>(p) * n] * sG2[p];
                }
                wv = wv * tau;
                W[static_cast<std::size_t>(row0 + r) + static_cast<std::size_t>(j) * n] = wv;
                my_vw += detail::device_conj(colj[r]) * wv;
            }
            my_vw = warp_allsum_dev<DevT, R>(my_vw);
            if (lane == 0) sRedD[warp] = my_vw;
            __syncthreads();
            if (lid == 0) {
                DevT dvw = ev_make_real<DevT, R>(R(0));
                for (int w = 0; w < 8; ++w) dvw += sRedD[w];
                sScale = -R(0.5) * tau * ev_real<DevT, R>(dvw); // reuse sScale as corr
            }
            __syncthreads();
            const R corr = sScale;
            for (int r = lid; r < len; r += nt) {
                W[static_cast<std::size_t>(row0 + r) + static_cast<std::size_t>(j) * n] += colj[r] * corr;
            }
            __syncthreads();
        }
    }
}

template <typename DevT, typename R>
__global__ void set_last_diag_kernel(
    int n, DevT* const* Aarray, int lda, R* d_base, R* e_base, int batchCount)
{
    const int b = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (b >= batchCount) return;
    const DevT* const A = Aarray[b];
    d_base[static_cast<std::size_t>(b) * n + (n - 1)] =
        ev_real<DevT, R>(A[static_cast<long long>(n - 1) + static_cast<long long>(n - 1) * lda]);
    e_base[static_cast<std::size_t>(b) * n + (n - 1)] = R(0);
}

template <typename DevT>
__global__ void fill_1stage_s1_ptrs_kernel(
    int k, int jb, int n,
    DevT* const* Aarray, int lda,
    DevT* W_base, int batchCount,
    DevT** pA22, DevT** pVk, DevT** pWk)
{
    const int b = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (b >= batchCount) return;
    DevT* const A = Aarray[b];
    pA22[b] = A + static_cast<long long>(k + jb) + static_cast<long long>(k + jb) * lda;
    pVk[b] = A + static_cast<long long>(k + jb) + static_cast<long long>(k) * lda;
    pWk[b] = W_base + static_cast<std::size_t>(b) * (static_cast<std::size_t>(n) * 32)
           + static_cast<std::size_t>(k + jb);
}

// Build forward compact-WY Q = H_0 * H_1 * ... * H_{jb-1} = I - V * T * V^H
// (T upper triangular, ld = B) and zero-padded/conjugated panel Vc (and Vraw for complex).
// Runs with 256 threads (dim3(32, 8, 1)) per matrix for parallel copy and V^H*v_j products.
template <typename DevT, typename R, int B>
__global__ void build_1stage_wy_kernel(
    bool store_vraw, int k, int jb, int mp, int n,
    DevT* const* Aarray, int lda,
    const R* tau_base,
    DevT* Vc_base, DevT* Vraw_base, DevT* T_base, DevT* Y_base, DevT* Y2_base, DevT* Zrow_base, int nev,
    DevT** pVc, DevT** pVraw, DevT** pT, DevT** pY, DevT** pY2, DevT** pZ,
    int batchCount)
{
    __shared__ DevT sT[B * B];
    __shared__ DevT sTmp[B];
    __shared__ R sTau;
    const int lane = static_cast<int>(threadIdx.x); // 0..31
    const int warp = static_cast<int>(threadIdx.y); // 0..7
    const int lid = warp * 32 + lane;
    constexpr int nt = 256;

    for (int b = static_cast<int>(blockIdx.x); b < batchCount; b += static_cast<int>(gridDim.x)) {
        const DevT* const A = Aarray[b];
        const R* const tau_arr = tau_base + static_cast<std::size_t>(b) * n;
        DevT* const Vc = Vc_base + static_cast<std::size_t>(b) * (static_cast<std::size_t>(n) * B);
        DevT* const Vraw = store_vraw ? (Vraw_base + static_cast<std::size_t>(b) * (static_cast<std::size_t>(n) * B)) : Vc;
        DevT* const Tout = T_base + static_cast<std::size_t>(b) * (B * B);

        if (lid == 0) {
            pVc[b] = Vc;
            pVraw[b] = Vraw;
            pT[b] = Tout;
            pY[b] = Y_base + static_cast<std::size_t>(b) * (static_cast<std::size_t>(n) * nev);
            pY2[b] = Y2_base + static_cast<std::size_t>(b) * (static_cast<std::size_t>(nev) * B);
            pZ[b] = Zrow_base + static_cast<std::size_t>(b) * (static_cast<std::size_t>(n) * nev)
                  + static_cast<std::size_t>(k + 1) * nev;
        }
        for (int idx = lid; idx < B * B; idx += nt) sT[idx] = ev_make_real<DevT, R>(R(0));
        __syncthreads();

        // Copy lower-trapezoidal reflectors v_0..v_{jb-1} (strictly upper zeroed, diagonal = 1).
        for (int c = 0; c < jb; ++c) {
            const R tau = tau_arr[k + c];
            for (int r = lid; r < mp; r += nt) {
                DevT vv = ev_make_real<DevT, R>(R(0));
                if (tau != R(0)) {
                    if (r == c) vv = ev_make_real<DevT, R>(R(1));
                    else if (r > c) vv = A[static_cast<long long>(k + 1 + r) + static_cast<long long>(k + c) * lda];
                }
                Vc[static_cast<std::size_t>(r) + static_cast<std::size_t>(c) * n] = detail::device_conj(vv);
                if (store_vraw) Vraw[static_cast<std::size_t>(r) + static_cast<std::size_t>(c) * n] = vv;
            }
        }
        __syncthreads();

        // Build upper triangular T: T[0:j, j] = -tau_j * T[0:j, 0:j] * (V[:, 0:j]^H * v_j), T[j, j] = tau_j.
        for (int j = 0; j < jb; ++j) {
            if (lid == 0) sTau = tau_arr[k + j];
            __syncthreads();
            const R tau = sTau;
            if (tau == R(0)) {
                __syncthreads();
                continue;
            }
            const DevT* const vj_col = Vraw + static_cast<std::size_t>(j) * n;
            for (int c = warp; c < j; c += 8) {
                DevT dot = ev_make_real<DevT, R>(R(0));
                const DevT* const vc_col = Vc + static_cast<std::size_t>(c) * n;
                for (int r = j + lane; r < mp; r += 32) {
                    dot += vc_col[r] * vj_col[r];
                }
                dot = warp_allsum_dev<DevT, R>(dot);
                if (lane == 0) sTmp[c] = dot;
            }
            __syncthreads();
            if (lid < j) {
                DevT acc = ev_make_real<DevT, R>(R(0));
                for (int p = lid; p < j; ++p) {
                    acc += sT[lid + p * B] * sTmp[p];
                }
                sT[lid + j * B] = ev_make_real<DevT, R>(-tau) * acc;
            } else if (lid == j) {
                sT[j + j * B] = ev_make_real<DevT, R>(tau);
            }
            __syncthreads();
        }

        for (int idx = lid; idx < B * B; idx += nt) Tout[idx] = sT[idx];
        __syncthreads();
    }
}

template <typename T>
std::size_t heevd_batched_1stage_gpu_workspace_bytes(bool vectors, int n, int nev, int batchCount)
{
    using R = typename real_type<T>::type;
    if (n <= kSmallMaxN || batchCount <= 0) return 0;
    const std::size_t b = static_cast<std::size_t>(batchCount);
    const std::size_t nn = static_cast<std::size_t>(n);
    const std::size_t bb = static_cast<std::size_t>(kBandB);
    constexpr bool is_complex = !std::is_same_v<T, R>;

    std::size_t total = 0;
    total += eig_align256(b * nn * bb * sizeof(T));                              // d_U (V_conj in S4)
    total += eig_align256(b * nn * bb * sizeof(T));                              // d_W (W in S1, V_raw in S4)
    total += eig_align256(b * bb * bb * sizeof(T));                              // d_T
    total += eig_align256(b * nn * sizeof(R));                                   // d_d
    total += eig_align256(b * nn * sizeof(R));                                   // d_e
    total += eig_align256(b * nn * sizeof(R));                                   // d_tau
    total += eig_align256(b * nn * sizeof(int));                                 // d_perm
    total += eig_align256(6 * b * sizeof(void*));                                // ptr arrays
    if (batchCount < kMaxCoopSlots) {
        total += eig_align256(static_cast<std::size_t>(kMaxCoopSlots) * sizeof(T));      // d_dvw
        total += eig_align256(b * 2 * bb * sizeof(T));                                   // d_g
        total += eig_align256(b * 2 * sizeof(int));                                      // d_bar
    }
    if (vectors && nev > 0) {
        if constexpr (is_complex) total += eig_align256(b * nn * sizeof(T));     // d_phase
        total += eig_align256(b * nn * nn * sizeof(R));                          // d_Ztri
        total += eig_align256(b * nn * static_cast<std::size_t>(nev) * sizeof(T)); // d_Zrow
        total += eig_align256(b * nn * static_cast<std::size_t>(nev) * sizeof(T)); // d_Zcol (Y in S4)
        const std::size_t st_bytes = stedc_batched_gpu_workspace_bytes<R>(n, batchCount);
        const std::size_t y2_bytes = b * static_cast<std::size_t>(nev) * bb * sizeof(T);
        total += eig_align256(std::max(st_bytes, y2_bytes));                     // d_stedc (reused as Y2 in S4)
    }
    return total;
}

template <typename T>
void heevd_batched_1stage_gpu_launch(
    const DdlaHandle_t& handle,
    bool vectors,
    bool upper,
    int n,
    int nev,
    T* const Aarray[],
    int lda,
    typename real_type<T>::type* const Warray[],
    T* const Zarray[],
    int ldz,
    int* infoArray,
    int batchCount,
    void* backend_work,
    std::size_t backend_bytes)
{
    if (n <= 0 || batchCount <= 0) return;
    using DevT = detail::DeviceScalarT<T>;
    using R = typename real_type<T>::type;
    const bool want_vecs = vectors && (nev > 0);
    constexpr bool is_complex = !std::is_same_v<T, R>;
    auto* const stream = static_cast<gpuStream_t>(handle->stream);

    if (n == 1) {
        const unsigned gx = static_cast<unsigned>((batchCount + 255) / 256);
        eig_n1_kernel<DevT, R><<<gx, 256, 0, stream>>>(
            want_vecs, reinterpret_cast<DevT* const*>(Aarray), Warray,
            want_vecs ? reinterpret_cast<DevT* const*>(Zarray) : nullptr, infoArray, batchCount);
        GPU_CHECK(gpuGetLastError());
        return;
    }
    if (n <= kSmallMaxN) {
        const unsigned gx = static_cast<unsigned>(std::min(batchCount, 65535));
        small_heevd_kernel<DevT, R, kSmallMaxN><<<gx, dim3(32, 4, 1), 0, stream>>>(
            upper, want_vecs, n, nev, reinterpret_cast<DevT* const*>(Aarray), lda,
            Warray, want_vecs ? reinterpret_cast<DevT* const*>(Zarray) : nullptr, ldz, infoArray, batchCount);
        GPU_CHECK(gpuGetLastError());
        return;
    }

    const std::size_t b = static_cast<std::size_t>(batchCount);
    const std::size_t nn = static_cast<std::size_t>(n);
    const std::size_t bb = static_cast<std::size_t>(kBandB);
    char* cur = static_cast<char*>(backend_work);
    auto carve = [&](std::size_t bytes) -> char* {
        char* p = cur;
        cur += eig_align256(bytes);
        return p;
    };

    T* const d_U = reinterpret_cast<T*>(carve(b * nn * bb * sizeof(T)));
    T* const d_W = reinterpret_cast<T*>(carve(b * nn * bb * sizeof(T)));
    T* const d_T = reinterpret_cast<T*>(carve(b * bb * bb * sizeof(T)));
    R* const d_d = reinterpret_cast<R*>(carve(b * nn * sizeof(R)));
    R* const d_e = reinterpret_cast<R*>(carve(b * nn * sizeof(R)));
    R* const d_tau = reinterpret_cast<R*>(carve(b * nn * sizeof(R)));
    int* const d_perm = reinterpret_cast<int*>(carve(b * nn * sizeof(int)));
    T** const p0 = reinterpret_cast<T**>(carve(6 * b * sizeof(void*)));
    T** const p1 = p0 + b;
    T** const p2 = p1 + b;
    T** const p3 = p2 + b;
    T** const p4 = p3 + b;
    T** const p5 = p4 + b;

    T* d_dvw = nullptr;
    T* d_g = nullptr;
    int* d_bar = nullptr;
    if (batchCount < kMaxCoopSlots) {
        d_dvw = reinterpret_cast<T*>(carve(static_cast<std::size_t>(kMaxCoopSlots) * sizeof(T)));
        d_g = reinterpret_cast<T*>(carve(b * 2 * bb * sizeof(T)));
        d_bar = reinterpret_cast<int*>(carve(b * 2 * sizeof(int)));
    }

    T* d_phase = nullptr;
    R* d_Ztri = nullptr;
    T* d_Zrow = nullptr;
    T* d_Zcol = nullptr;
    void* d_stedc = nullptr;
    std::size_t stedc_bytes = 0;
    if (want_vecs) {
        if constexpr (is_complex) d_phase = reinterpret_cast<T*>(carve(b * nn * sizeof(T)));
        d_Ztri = reinterpret_cast<R*>(carve(b * nn * nn * sizeof(R)));
        d_Zrow = reinterpret_cast<T*>(carve(b * nn * static_cast<std::size_t>(nev) * sizeof(T)));
        d_Zcol = reinterpret_cast<T*>(carve(b * nn * static_cast<std::size_t>(nev) * sizeof(T)));
        stedc_bytes = stedc_batched_gpu_workspace_bytes<R>(n, batchCount);
        const std::size_t y2_bytes = b * static_cast<std::size_t>(nev) * bb * sizeof(T);
        d_stedc = carve(std::max(stedc_bytes, y2_bytes));
    }
    assert(backend_work != nullptr && static_cast<std::size_t>(cur - static_cast<char*>(backend_work)) <= backend_bytes);
    (void)backend_bytes;

    const unsigned bgrid = static_cast<unsigned>(std::min(batchCount, 65535));
    const unsigned pgrid = static_cast<unsigned>((batchCount + 255) / 256);
    const unsigned gz = static_cast<unsigned>(std::min(batchCount, 32768));
    const T one(1), zero(0), neg_one(-1);
    const bool prof = (std::getenv("DDLA_EVD_PROFILE") != nullptr);
    auto stamp = [&](double& out, std::chrono::steady_clock::time_point& t_prev) {
        if (!prof) return;
        GPU_CHECK(gpuStreamSynchronize(stream));
        auto now = std::chrono::steady_clock::now();
        out = std::chrono::duration<double, std::milli>(now - t_prev).count();
        t_prev = now;
    };
    double t_s1 = 0, t_s3 = 0, t_s4 = 0;
    std::chrono::steady_clock::time_point t_prev;
    if (prof) { GPU_CHECK(gpuStreamSynchronize(stream)); t_prev = std::chrono::steady_clock::now(); }

    // 1. Complete full Hermitian A from uplo triangle.
    hermBatched_run<DdlaBackend::GPU, T>(handle, upper ? 'U' : 'L', n, Aarray, lda, batchCount, true);

    // 2. Stage 1: Blocked SYTRD/HETRD (panel nb = 32 + 2x gemmBatched rank-2k update).
    int coop_tiles = 1;
    const bool use_coop = (batchCount < kMaxCoopSlots && batchCount <= 32768);
    if (use_coop) {
        int dev = 0, sm_count = 0;
        if (gpuGetDevice(&dev) != gpuSuccess ||
            gpuDeviceGetAttribute(&sm_count, gpuDevAttrMultiProcessorCount, dev) != gpuSuccess || sm_count < 1) {
            sm_count = 1;
        }
        coop_tiles = std::min({sm_count / batchCount, kMaxCoopSlots / batchCount, std::max(1, (n - 1) / 32)});
        if (coop_tiles < 2) coop_tiles = 1;
        if (coop_tiles > 1) {
            GPU_CHECK(gpuMemsetAsync(d_bar, 0, b * 2 * sizeof(int), stream));
        }
    }
    const bool use_coop_panel = use_coop || (n <= kCoopLDS + 1);
    for (int k = 0; k < n - 1; k += kBandB) {
        const int jb = std::min(kBandB, n - 1 - k);
        if (use_coop_panel) {
            hetrd_panel_coop_kernel<DevT, R, kBandB><<<dim3(coop_tiles, gz, 1), dim3(32, 8, 1), 0, stream>>>(
                k, n, jb, coop_tiles, reinterpret_cast<DevT* const*>(Aarray), lda,
                reinterpret_cast<DevT*>(d_W), d_d, d_e, d_tau,
                reinterpret_cast<DevT*>(d_phase),
                reinterpret_cast<DevT*>(d_dvw),
                reinterpret_cast<DevT*>(d_g), d_bar, batchCount);
        } else {
            hetrd_panel_kernel<DevT, R, kBandB><<<bgrid, dim3(32, 8, 1), 0, stream>>>(
                k, n, jb, reinterpret_cast<DevT* const*>(Aarray), lda,
                reinterpret_cast<DevT*>(d_W), d_d, d_e, d_tau,
                reinterpret_cast<DevT*>(d_phase), batchCount);
        }
        GPU_CHECK(gpuGetLastError());

        const int m_rem = n - k - jb;
        if (m_rem > 0) {
            fill_1stage_s1_ptrs_kernel<DevT><<<pgrid, 256, 0, stream>>>(
                k, jb, n, reinterpret_cast<DevT* const*>(Aarray), lda,
                reinterpret_cast<DevT*>(d_W), batchCount,
                reinterpret_cast<DevT**>(p0), reinterpret_cast<DevT**>(p1), reinterpret_cast<DevT**>(p2));
            GPU_CHECK(gpuGetLastError());
            blas_impl::gemmBatched_run<DdlaBackend::GPU, T>(
                handle, 'N', 'C', m_rem, m_rem, jb, neg_one, p1, lda, p2, n, one, p0, lda, batchCount);
            blas_impl::gemmBatched_run<DdlaBackend::GPU, T>(
                handle, 'N', 'C', m_rem, m_rem, jb, neg_one, p2, n, p1, lda, one, p0, lda, batchCount);
        }
    }
    set_last_diag_kernel<DevT, R><<<pgrid, 256, 0, stream>>>(
        n, reinterpret_cast<DevT* const*>(Aarray), lda, d_d, d_e, batchCount);
    GPU_CHECK(gpuGetLastError());
    stamp(t_s1, t_prev);

    // 3. Stage 2 (tridiagonal eigensolve): STEDC for vectors, steqr for values-only.
    if (want_vecs) {
        stedc_batched_gpu_launch<R>(
            handle, n, nev, d_d, d_e, d_Ztri, reinterpret_cast<R*>(d_Zrow), Warray, d_perm, infoArray, batchCount, d_stedc, stedc_bytes);
    } else {
        steqr_batched_kernel<R><<<bgrid, kSteqrBlock, 0, stream>>>(
            false, n, d_d, d_e, nullptr, Warray, d_perm, infoArray, batchCount);
        GPU_CHECK(gpuGetLastError());
    }
    stamp(t_s3, t_prev);

    if (!want_vecs) {
        if (prof) std::printf("  [prof-1s] n=%d nev=%d b=%d S1=%.2f S3=%.2f\n", n, nev, batchCount, t_s1, t_s3);
        return;
    }

    // 4. Stage 3 (back-transform): blocked reverse compact-WY on d_Zrow ('N','N' + 'N','T').
    pack_zrow_kernel<DevT, R><<<dim3((nev + 15) / 16, (n + 15) / 16, gz), dim3(16, 16, 1), 0, stream>>>(
        n, nev, d_Ztri, reinterpret_cast<const DevT*>(d_phase), d_perm,
        reinterpret_cast<DevT*>(d_Zrow), batchCount);
    GPU_CHECK(gpuGetLastError());

    const int last_k = ((n - 2) / kBandB) * kBandB;
    for (int k = last_k; k >= 0; k -= kBandB) {
        const int jb = std::min(kBandB, n - 1 - k);
        const int mp = n - k - 1;
        if (mp <= 1) continue;
        build_1stage_wy_kernel<DevT, R, kBandB><<<bgrid, dim3(32, 8, 1), 0, stream>>>(
            is_complex, k, jb, mp, n,
            reinterpret_cast<DevT* const*>(Aarray), lda, d_tau,
            reinterpret_cast<DevT*>(d_U), reinterpret_cast<DevT*>(d_W),
            reinterpret_cast<DevT*>(d_T), reinterpret_cast<DevT*>(d_Zcol),
            reinterpret_cast<DevT*>(d_stedc), reinterpret_cast<DevT*>(d_Zrow), nev,
            reinterpret_cast<DevT**>(p0), reinterpret_cast<DevT**>(p1),
            reinterpret_cast<DevT**>(p2), reinterpret_cast<DevT**>(p3),
            reinterpret_cast<DevT**>(p4), reinterpret_cast<DevT**>(p5), batchCount);
        GPU_CHECK(gpuGetLastError());

        // Z_sub^T (nev x mp, ld=nev) -= ((Z_sub^T * conj(V)) * T^T) * V^T
        blas_impl::gemmBatched_run<DdlaBackend::GPU, T>(
            handle, 'N', 'N', nev, jb, mp, one, p5, nev, p0, n, zero, p3, nev, batchCount);
        blas_impl::gemmBatched_run<DdlaBackend::GPU, T>(
            handle, 'N', 'T', nev, jb, jb, one, p3, nev, p2, kBandB, zero, p4, nev, batchCount);
        blas_impl::gemmBatched_run<DdlaBackend::GPU, T>(
            handle, 'N', 'T', nev, mp, jb, neg_one, p4, nev, p1, n, one, p5, nev, batchCount);
    }

    transpose_copy_zrow_to_Z_kernel<DevT><<<dim3((nev + 15) / 16, (n + 15) / 16, gz), dim3(16, 16, 1), 0, stream>>>(
        n, nev, reinterpret_cast<const DevT*>(d_Zrow), reinterpret_cast<DevT* const*>(Zarray), ldz, batchCount);
    GPU_CHECK(gpuGetLastError());
    stamp(t_s4, t_prev);
    if (prof) {
        std::printf("  [prof-1s] n=%d nev=%d b=%d S1=%.2f S3=%.2f S4=%.2f\n",
                    n, nev, batchCount, t_s1, t_s3, t_s4);
        std::fflush(stdout);
    }
}

#define INSTANTIATE_HEEVD_GPU(TYPE)                                            \
    template std::size_t heevd_batched_gpu_workspace_bytes<TYPE>(              \
        bool, int, int, int);                                                  \
    template void heevd_batched_gpu_launch<TYPE>(                              \
        const DdlaHandle_t&, bool, bool, int, int, TYPE* const[], int,         \
        typename real_type<TYPE>::type* const[], TYPE* const[], int, int*,     \
        int, void*, std::size_t);                                              \
    template std::size_t heevd_batched_1stage_gpu_workspace_bytes<TYPE>(       \
        bool, int, int, int);                                                  \
    template void heevd_batched_1stage_gpu_launch<TYPE>(                       \
        const DdlaHandle_t&, bool, bool, int, int, TYPE* const[], int,         \
        typename real_type<TYPE>::type* const[], TYPE* const[], int, int*,     \
        int, void*, std::size_t)

DDLA_FOR_EACH_TYPE(INSTANTIATE_HEEVD_GPU)
#undef INSTANTIATE_HEEVD_GPU

#endif // DDLA_HAS_GPU

} // namespace lapack_impl
} // namespace ddla

