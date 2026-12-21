#include "BLAS/blas_impl.h"
#include "ddla_connector.h"
#include "ddla_stream.h"
#include "helpers.h"
#include "instantiate.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace ddla {
namespace lapack_impl {

#if DDLA_HAS_GPU

namespace {

constexpr int kLeafMax = 32;
constexpr int kMaxLeaves = 4096; // handles up to n = 32 * 4096 = 131072
constexpr int kMaxLevelNodes = kMaxLeaves / 2;

inline std::size_t st_align256(std::size_t bytes)
{
    return ((bytes + 255) / 256) * 256;
}

struct MergeTree {
    int num_leaves = 0;
    int leaf_lo[kMaxLeaves];
    int leaf_hi[kMaxLeaves];
    int depth = 0;
};

inline void compute_tree_depth_rec(int lo, int hi, int d, int& depth)
{
    if (hi - lo <= kLeafMax) return;
    const int mid = lo + (hi - lo) / 2;
    if (d + 1 > depth) depth = d + 1;
    compute_tree_depth_rec(lo, mid, d + 1, depth);
    compute_tree_depth_rec(mid, hi, d + 1, depth);
}

inline void collect_level_rec(int lo, int hi, int d, int target_d, int* nlo, int* nmid, int* nhi, int& count)
{
    if (hi - lo <= kLeafMax) return;
    const int mid = lo + (hi - lo) / 2;
    if (d == target_d) {
        nlo[count] = lo;
        nmid[count] = mid;
        nhi[count] = hi;
        ++count;
        return;
    }
    collect_level_rec(lo, mid, d + 1, target_d, nlo, nmid, nhi, count);
    collect_level_rec(mid, hi, d + 1, target_d, nlo, nmid, nhi, count);
}

inline void collect_leaves_rec(int lo, int hi, int& count, int* l_lo, int* l_hi)
{
    if (hi - lo <= kLeafMax) {
        l_lo[count] = lo;
        l_hi[count] = hi;
        ++count;
        return;
    }
    const int mid = lo + (hi - lo) / 2;
    collect_leaves_rec(lo, mid, count, l_lo, l_hi);
    collect_leaves_rec(mid, hi, count, l_lo, l_hi);
}

inline MergeTree build_merge_tree(int n)
{
    if (n > kMaxLeaves * kLeafMax) {
        throw std::invalid_argument("stedcBatched: n exceeds supported merge tree capacity");
    }
    MergeTree t;
    compute_tree_depth_rec(0, n, 0, t.depth);
    collect_leaves_rec(0, n, t.num_leaves, t.leaf_lo, t.leaf_hi);
    return t;
}

// ---------------------------------------------------------------------------
// Scaling & rank-1 diagonal deflation before leaf solve
// ---------------------------------------------------------------------------
template <typename R>
__global__ void stedc_scale_and_split_kernel(
    int n, int num_cuts, const int* cut_pos,
    R* d_base, R* e_base, R* anorm_out, R* rho_cut_out, int* sign_cut_out, int batchCount)
{
    const int b = static_cast<int>(blockIdx.x);
    if (b >= batchCount) return;
    R* const d = d_base + static_cast<std::size_t>(b) * n;
    R* const e = e_base + static_cast<std::size_t>(b) * n;

    if (threadIdx.x == 0) {
        R mx = R(0);
        for (int i = 0; i < n; ++i) mx = fmax(mx, fabs(d[i]));
        for (int i = 0; i < n - 1; ++i) mx = fmax(mx, fabs(e[i]));
        anorm_out[b] = mx;
        if (mx > R(0)) {
            const R inv = R(1) / mx;
            for (int i = 0; i < n; ++i) d[i] *= inv;
            for (int i = 0; i < n - 1; ++i) e[i] *= inv;
        }
        for (int c = 0; c < num_cuts; ++c) {
            const int mid = cut_pos[c];
            const R beta = e[mid - 1];
            const R rho = fabs(beta);
            rho_cut_out[static_cast<std::size_t>(b) * num_cuts + c] = rho;
            sign_cut_out[static_cast<std::size_t>(b) * num_cuts + c] = (beta >= R(0)) ? 1 : -1;
            d[mid - 1] -= rho;
            d[mid] -= rho;
        }
    }
}

// ---------------------------------------------------------------------------
// Parallel leaf solver: 1 CTA per (leaf, batch), size <= 32, in LDS
// ---------------------------------------------------------------------------
template <typename R, int MAXL>
__global__ void stedc_leaves_kernel(
    int n, int num_leaves, const int* leaf_lo, const int* leaf_hi,
    R* d_base, R* e_base, R* Z_base, int* infoArray, int batchCount)
{
    __shared__ R sD[MAXL];
    __shared__ R sE[MAXL];
    __shared__ R sQ[MAXL * (MAXL + 1)];
    __shared__ R sC, sS;
    __shared__ int sL, sM, sPerm[MAXL], sInfo;

    const int leaf = static_cast<int>(blockIdx.x);
    const int b = static_cast<int>(blockIdx.y);
    if (leaf >= num_leaves || b >= batchCount) return;

    const int lo = leaf_lo[leaf];
    const int sz = leaf_hi[leaf] - lo;
    const int qld = MAXL + 1;
    const int lid = static_cast<int>(threadIdx.x);
    const int nt = static_cast<int>(blockDim.x);

    R* const d = d_base + static_cast<std::size_t>(b) * n + lo;
    R* const e = e_base + static_cast<std::size_t>(b) * n + lo;
    R* const Z = Z_base + static_cast<std::size_t>(b) * (static_cast<std::size_t>(n) * n);

    for (int i = lid; i < sz; i += nt) {
        sD[i] = d[i];
        sE[i] = (i < sz - 1) ? e[i] : R(0);
    }
    for (int idx = lid; idx < sz * sz; idx += nt) {
        const int r = idx % sz;
        const int c = idx / sz;
        sQ[r + c * qld] = (r == c) ? R(1) : R(0);
    }
    if (lid == 0) { sM = sz - 1; sInfo = 0; }
    __syncthreads();

    const R eps = (sizeof(R) == 4) ? R(1.1920928955078125e-7) : R(2.2204460492503131e-16);
    const R safmin = (sizeof(R) == 4) ? R(1.1754943508222875e-38) : R(2.2250738585072014e-308);
    const int max_iter = 30 * sz;
    int iter = 0;

    while (sz > 1) {
        if (lid == 0) {
            while (sM > 0) {
                const R thresh = eps * (fabs(sD[sM - 1]) + fabs(sD[sM])) + safmin;
                if (fabs(sE[sM - 1]) <= thresh) { sE[sM - 1] = R(0); --sM; }
                else break;
            }
            if (sM > 0) {
                int l = sM - 1;
                while (l > 0) {
                    const R thresh = eps * (fabs(sD[l - 1]) + fabs(sD[l])) + safmin;
                    if (fabs(sE[l - 1]) <= thresh) { sE[l - 1] = R(0); break; }
                    --l;
                }
                sL = l;
            }
        }
        __syncthreads();
        if (sM == 0) break;
        if (iter >= max_iter) { if (lid == 0) sInfo = 1; __syncthreads(); break; }
        ++iter;

        const int l = sL, m = sM;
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
                const R a = sD[k], bv = sE[k], d1 = sD[k + 1];
                sD[k] = c * c * a - R(2) * c * s * bv + s * s * d1;
                sD[k + 1] = s * s * a + R(2) * c * s * bv + c * c * d1;
                sE[k] = c * s * (a - d1) + (c * c - s * s) * bv;
                if (k < m - 1) {
                    const R ek1 = sE[k + 1];
                    z = -s * ek1;
                    sE[k + 1] = c * ek1;
                    x = sE[k];
                }
                sC = c; sS = s;
            }
            __syncthreads();
            const R c = sC, s = sS;
            for (int r = lid; r < sz; r += nt) {
                const R q0 = sQ[r + k * qld];
                const R q1 = sQ[r + (k + 1) * qld];
                sQ[r + k * qld] = q0 * c - q1 * s;
                sQ[r + (k + 1) * qld] = q0 * s + q1 * c;
            }
            __syncthreads();
        }
    }

    if (lid == 0) {
        if (sInfo != 0) atomicExch(&infoArray[b], sInfo);
        for (int i = 0; i < sz; ++i) sPerm[i] = i;
        for (int i = 0; i < sz; ++i) {
            int best = i;
            for (int j = i + 1; j < sz; ++j) if (sD[sPerm[j]] < sD[sPerm[best]]) best = j;
            const int tmp = sPerm[i]; sPerm[i] = sPerm[best]; sPerm[best] = tmp;
        }
        for (int i = 0; i < sz; ++i) d[i] = sD[sPerm[i]];
    }
    __syncthreads();

    for (int idx = lid; idx < sz * sz; idx += nt) {
        const int r = idx % sz;
        const int c = idx / sz;
        Z[static_cast<std::size_t>(lo + r) + static_cast<std::size_t>(lo + c) * n] = sQ[r + sPerm[c] * qld];
    }
}

// Sort indices in shared memory. Break ties by original column so the
// permutation is deterministic even for repeated eigenvalues. Bound LDS
// consumption for large merges by retaining the in-place fallback.
constexpr int kSortLimit = 2048;

template <typename R>
std::size_t sort_bytes(int n)
{
    if (n > kSortLimit) return 0;
    int width = 1;
    while (width < n) width *= 2;
    return width * (sizeof(R) + sizeof(int));
}

template <typename R>
__device__ void sort_columns(const R* d, int* perm, int n)
{
    const int lid = static_cast<int>(threadIdx.x);
    const int nt = static_cast<int>(blockDim.x);
    if (n > kSortLimit) {
        if (lid == 0) {
            for (int i = 0; i < n; ++i) perm[i] = i;
            for (int gap = n / 2; gap > 0; gap /= 2) {
                for (int i = gap; i < n; ++i) {
                    const int key = perm[i];
                    int j = i;
                    while (j >= gap && d[perm[j - gap]] > d[key]) {
                        perm[j] = perm[j - gap];
                        j -= gap;
                    }
                    perm[j] = key;
                }
            }
        }
        __syncthreads();
        return;
    }
    extern __shared__ double sort_storage[];
    int width = 1;
    while (width < n) width *= 2;
    R* keys = reinterpret_cast<R*>(sort_storage);
    int* idx = reinterpret_cast<int*>(keys + width);
    for (int i = lid; i < width; i += nt) {
        keys[i] = i < n ? d[i] : R(0);
        idx[i] = i;
    }
    __syncthreads();
    for (int span = 2; span <= width; span *= 2) {
        for (int step = span / 2; step; step /= 2) {
            for (int pair = lid; pair < width / 2; pair += nt) {
                const int i = 2 * pair - (pair & (step - 1));
                const int j = i + step;
                const int x = idx[i], y = idx[j];
                const bool greater = x >= n || y >= n ? x > y :
                    (keys[x] > keys[y] || (keys[x] == keys[y] && x > y));
                if (greater != ((i & span) != 0)) {
                    idx[i] = y;
                    idx[j] = x;
                }
            }
            __syncthreads();
        }
    }
    for (int i = lid; i < n; i += nt) perm[i] = idx[i];
    __syncthreads();
}

// ---------------------------------------------------------------------------
// Merge Step A: sort, deflate, permute active columns to front [0..k-1]
// ---------------------------------------------------------------------------
template <typename R>
__global__ void stedc_deflate_kernel(
    int n, int num_nodes, const int* node_lo, const int* node_mid, const int* node_hi,
    const int* node_cut_idx, int num_cuts,
    const R* rho_cut_base, const int* sign_cut_base,
    R* d_base, R* Z_base, R* Ztmp_base,
    R* delta_base, R* zvec_base, R* rho_eff_base,
    int* k_base, int* perm_base, R* U_base, int batchCount)
{
    const int nd = static_cast<int>(blockIdx.x);
    const int b = static_cast<int>(blockIdx.y);
    if (nd >= num_nodes || b >= batchCount) return;

    const int lo = node_lo[nd];
    const int mid = node_mid[nd];
    const int hi = node_hi[nd];
    const int sz = hi - lo;
    const int n1 = mid - lo;
    const int cut_i = node_cut_idx[nd];
    const R rho_raw = rho_cut_base[static_cast<std::size_t>(b) * num_cuts + cut_i];
    const R sgn = R(sign_cut_base[static_cast<std::size_t>(b) * num_cuts + cut_i]);
    const R eps = (sizeof(R) == 4) ? R(1.1920928955078125e-7) : R(2.2204460492503131e-16);

    R* const d = d_base + static_cast<std::size_t>(b) * n;
    R* const Z = Z_base + static_cast<std::size_t>(b) * (static_cast<std::size_t>(n) * n);
    R* const Ztmp = Ztmp_base + static_cast<std::size_t>(b) * (static_cast<std::size_t>(n) * n);
    R* const delta = delta_base + static_cast<std::size_t>(b) * n + lo;
    R* const zvec = zvec_base + static_cast<std::size_t>(b) * n + lo;
    int* const perm = perm_base + static_cast<std::size_t>(b) * n + lo;
    R* const U = U_base + static_cast<std::size_t>(b) * (static_cast<std::size_t>(n) * n);

    const int lid = static_cast<int>(threadIdx.x);
    const int nt = static_cast<int>(blockDim.x);

    __shared__ int sFullDeflate, sRotations;
    __shared__ R sRhoEff;

    // 1. Copy Z[lo:hi, lo:hi] into Ztmp[lo:hi, lo:hi] temporarily to gather perm cleanly.
    // Form zvec[i] = (i < n1 ? sgn * Z[mid-1, lo+i] : Z[mid, lo+i]).
    for (int i = lid; i < sz; i += nt) {
        const R zv = (i < n1)
            ? (sgn * Z[static_cast<std::size_t>(mid - 1) + static_cast<std::size_t>(lo + i) * n])
            : Z[static_cast<std::size_t>(mid) + static_cast<std::size_t>(lo + i) * n];
        zvec[i] = zv;
    }
    for (int idx = lid; idx < sz * sz; idx += nt) {
        const int r = idx % sz;
        const int c = idx / sz;
        Ztmp[static_cast<std::size_t>(lo + r) + static_cast<std::size_t>(lo + c) * n] =
            Z[static_cast<std::size_t>(lo + r) + static_cast<std::size_t>(lo + c) * n];
    }
    __syncthreads();

    // 2. Gather the sorted diagonal and update vector before deflation.
    sort_columns(d + lo, perm, sz);
    R* const sz_arr = U + static_cast<std::size_t>(lo) * n + lo;
    int* const is_def = reinterpret_cast<int*>(sz_arr + n);
    // Every internal node has at least 33 columns. Use four more scratch
    // columns until U is initialized to the identity below.
    R* const cosines = sz_arr + 2 * n;
    R* const sines = sz_arr + 3 * n;
    int* const from = reinterpret_cast<int*>(sz_arr + 4 * n);
    int* const to = reinterpret_cast<int*>(sz_arr + 5 * n);
    for (int i = lid; i < sz; i += nt) {
        delta[i] = d[lo + perm[i]];
        sz_arr[i] = zvec[perm[i]];
        is_def[i] = 0;
    }
    __syncthreads();
    const R rho2 = rho_raw;
    if (lid == 0) {
        R d_max = R(0), z_max = R(0);
        for (int i = 0; i < sz; ++i) {
            d_max = fmax(d_max, fabs(delta[i]));
            z_max = fmax(z_max, fabs(sz_arr[i]));
        }
        const R tol = R(8) * eps * fmax(d_max, z_max);
        sFullDeflate = rho2 * z_max <= tol;
        int count = 0;
        if (sFullDeflate) {
            for (int i = 0; i < sz; ++i) d[lo + i] = delta[i];
        } else {
            int last = -1;
            for (int i = 0; i < sz; ++i) {
                if (rho2 * fabs(sz_arr[i]) <= tol) {
                    is_def[i] = 1;
                    continue;
                }
                if (last >= 0 && delta[i] - delta[last] <= tol) {
                    const R a = sz_arr[last], bv = sz_arr[i];
                    const R r = hypot(a, bv);
                    cosines[count] = bv / r;
                    sines[count] = a / r;
                    from[count] = lo + perm[last];
                    to[count] = lo + perm[i];
                    ++count;
                    sz_arr[last] = R(0);
                    sz_arr[i] = r;
                    is_def[last] = 1;
                }
                last = i;
            }
        }
        sRotations = count;
    }
    __syncthreads();
    // Replay in order. A row always belongs to the same thread, including
    // chains of rotations, so no per-eigenvalue barrier is required.
    for (int i = 0; i < sRotations; ++i) {
        const R c = cosines[i], s = sines[i];
        R* const x = Ztmp + static_cast<std::size_t>(from[i]) * n + lo;
        R* const y = Ztmp + static_cast<std::size_t>(to[i]) * n + lo;
        for (int rr = lid; rr < sz; rr += nt) {
            const R q0 = x[rr], q1 = y[rr];
            x[rr] = c * q0 - s * q1;
            y[rr] = s * q0 + c * q1;
        }
    }

    if (lid == 0) {
        int k = 0;
        if (!sFullDeflate) {
            // Compact active entries into [0..k-1] and deflated into [k..sz-1].
            int* const new_perm = reinterpret_cast<int*>(&Z[static_cast<std::size_t>(lo) + static_cast<std::size_t>(lo) * n]);
            R z2_sum = R(0);
            int ak = 0;
            int dk = sz - 1;
            for (int i = 0; i < sz; ++i) {
                if (!is_def[i]) {
                    d[lo + ak] = delta[i];
                    zvec[ak] = sz_arr[i];
                    z2_sum += sz_arr[i] * sz_arr[i];
                    new_perm[ak] = perm[i];
                    ++ak;
                } else {
                    d[lo + dk] = delta[i];
                    zvec[dk] = R(0);
                    new_perm[dk] = perm[i];
                    --dk;
                }
            }
            k = ak;
            if (k == 1) {
                d[lo + 0] += rho2 * z2_sum;
                k = 0;
                z2_sum = R(1);
            } else if (k > 1) {
                const R inv_z = R(1) / sqrt(z2_sum);
                for (int i = 0; i < k; ++i) {
                    delta[i] = d[lo + i];
                    zvec[i] *= inv_z;
                }
                sRhoEff = rho2 * z2_sum;
            }
            for (int i = 0; i < sz; ++i) perm[i] = new_perm[i];
        }
        if (k == 0) sRhoEff = R(0);
        k_base[static_cast<std::size_t>(b) * num_nodes + nd] = k;
        rho_eff_base[static_cast<std::size_t>(b) * num_nodes + nd] = sRhoEff;
    }
    __syncthreads();

    // 3. Copy permuted Ztmp -> Z (active columns at [lo..lo+k-1], deflated at [lo+k..hi-1]).
    for (int idx = lid; idx < sz * sz; idx += nt) {
        const int r = idx % sz;
        const int c = idx / sz;
        const int src_c = perm[c];
        Z[static_cast<std::size_t>(lo + r) + static_cast<std::size_t>(lo + c) * n] =
            Ztmp[static_cast<std::size_t>(lo + r) + static_cast<std::size_t>(lo + src_c) * n];
    }
    // Initialize U[lo:hi, lo:hi] = I_sz so deflated columns pass straight through gemmBatched.
    for (int idx = lid; idx < sz * sz; idx += nt) {
        const int r = idx % sz;
        const int c = idx / sz;
        U[static_cast<std::size_t>(lo + r) + static_cast<std::size_t>(lo + c) * n] = (r == c) ? R(1) : R(0);
    }
}

// ---------------------------------------------------------------------------
// Merge Step B: Parallel secular root finder
// ---------------------------------------------------------------------------
template <int Lanes, typename R>
__device__ __forceinline__ R secular_sum(R x)
{
    #pragma unroll
    for (int step = Lanes / 2; step; step /= 2) x += gpuShflXor32(x, step);
    return x;
}

template <typename R, int Lanes>
__global__ void stedc_secular_kernel(
    int n, int num_nodes, const int* node_lo, const int* node_hi,
    const R* delta_base, const R* zvec_base, const R* rho_eff_base, const int* k_base,
    R* d_base, R* tau_base, int* org_right_base, int batchCount)
{
    const int nd = static_cast<int>(blockIdx.y);
    const int b = static_cast<int>(blockIdx.z);
    if (nd >= num_nodes || b >= batchCount) return;

    const int k = k_base[static_cast<std::size_t>(b) * num_nodes + nd];
    const int lane = static_cast<int>(threadIdx.x) % Lanes;
    const int m = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x) / Lanes;
    if (m >= k) return;

    const int lo = node_lo[nd];
    const R* const delta = delta_base + static_cast<std::size_t>(b) * n + lo;
    const R* const zvec = zvec_base + static_cast<std::size_t>(b) * n + lo;
    const R rho = rho_eff_base[static_cast<std::size_t>(b) * num_nodes + nd];
    const R eps = (sizeof(R) == 4) ? R(1.1920928955078125e-7) : R(2.2204460492503131e-16);

    int org_right = 0;
    R org = delta[m];
    R lo_b = R(0), hi_b = R(0), tau = R(0);

    if (m < k - 1) {
        const R gap = delta[m + 1] - delta[m];
        const R mid = R(0.5) * gap;
        R fm = lane == 0 ? R(1) : R(0);
        for (int j = lane; j < k; j += Lanes) {
            const R dj = delta[j] - delta[m];
            fm += (rho * zvec[j] * zvec[j]) / (dj - mid);
        }
        fm = secular_sum<Lanes>(fm);
        if (fm >= R(0)) {
            org_right = 0;
            org = delta[m];
            lo_b = R(0);
            hi_b = mid;
            tau = R(0.5) * mid;
        } else {
            org_right = 1;
            org = delta[m + 1];
            lo_b = -mid;
            hi_b = R(0);
            tau = -R(0.5) * mid;
        }

        for (int it = 0; it < 64; ++it) {
            R psi = R(0), dpsi = R(0), phi = R(0), dphi = R(0);
            for (int j = lane; j <= m; j += Lanes) {
                const R denom = (delta[j] - org) - tau;
                const R t = (rho * zvec[j] * zvec[j]) / denom;
                psi += t;
                dpsi += t / denom;
            }
            for (int j = m + 1 + lane; j < k; j += Lanes) {
                const R denom = (delta[j] - org) - tau;
                const R t = (rho * zvec[j] * zvec[j]) / denom;
                phi += t;
                dphi += t / denom;
            }
            psi = secular_sum<Lanes>(psi);
            dpsi = secular_sum<Lanes>(dpsi);
            phi = secular_sum<Lanes>(phi);
            dphi = secular_sum<Lanes>(dphi);
            const R w = R(1) + psi + phi;
            if (w <= R(0)) lo_b = fmax(lo_b, tau);
            else hi_b = fmin(hi_b, tau);

            if (fabs(w) <= R(8) * eps * (R(1) + fabs(psi) + fabs(phi)) ||
                (hi_b - lo_b) <= R(4) * eps * fmax(fabs(tau), R(1e-300))) {
                break;
            }

            // 2-pole rational Newton step (Li 1994 / dlaed4).
            const R del0 = (delta[m] - org) - tau;     // < 0
            const R del1 = (delta[m + 1] - org) - tau; // > 0
            const R c = R(1) + (psi - del0 * dpsi) + (phi - del1 * dphi);
            const R A = c;
            const R B = c * (del0 + del1) + del0 * del0 * dpsi + del1 * del1 * dphi;
            const R C = w * del0 * del1;
            R eta = R(0);
            const R disc = B * B - R(4) * A * C;
            if (disc >= R(0)) {
                const R sd = sqrt(disc);
                if (B <= R(0)) {
                    eta = (fabs(A) > R(0)) ? ((B - sd) / (R(2) * A)) : (C / fmin(B, -eps));
                } else {
                    eta = (R(2) * C) / (B + sd);
                }
            } else {
                eta = R(0.5) * (lo_b + hi_b) - tau;
            }
            R next = tau + eta;
            if (!(next > lo_b && next < hi_b) || !isfinite(next)) {
                next = R(0.5) * (lo_b + hi_b);
            }
            if (next == tau) break;
            tau = next;
        }
    } else {
        // Outermost root: m == k - 1, lies in (delta[k-1], delta[k-1] + rho).
        org_right = 0;
        org = delta[k - 1];
        lo_b = R(0);
        hi_b = rho;
        tau = R(0.5) * rho;
        // Tighten initial guess using the two-term tail estimate.
        const R t_init = (rho * zvec[k - 1] * zvec[k - 1]);
        if (t_init < hi_b) tau = fmax(R(0.5) * t_init, fmin(hi_b * R(0.5), t_init));
        for (int it = 0; it < 64; ++it) {
            R psi = R(0), dpsi = R(0);
            for (int j = lane; j < k; j += Lanes) {
                const R denom = (delta[j] - org) - tau;
                const R t = (rho * zvec[j] * zvec[j]) / denom;
                psi += t;
                dpsi += t / denom;
            }
            psi = secular_sum<Lanes>(psi);
            dpsi = secular_sum<Lanes>(dpsi);
            const R w = R(1) + psi;
            if (w <= R(0)) lo_b = fmax(lo_b, tau);
            else hi_b = fmin(hi_b, tau);
            if (fabs(w) <= R(8) * eps * (R(1) + fabs(psi)) ||
                (hi_b - lo_b) <= R(4) * eps * fmax(fabs(tau), R(1e-300))) {
                break;
            }
            const R del0 = -tau; // < 0
            const R c = R(1) + psi - del0 * dpsi;
            // c * (del0 - eta) + del0^2 * dpsi = 0 -> eta = del0 + del0^2 * dpsi / c
            R eta = (fabs(c) > R(0)) ? ((w * del0) / c) : (R(0.5) * (lo_b + hi_b) - tau);
            R next = tau + eta;
            if (!(next > lo_b && next < hi_b) || !isfinite(next)) {
                next = R(0.5) * (lo_b + hi_b);
            }
            if (next == tau) break;
            tau = next;
        }
    }

    if (lane != 0) return;
    (void)node_hi;
    tau_base[static_cast<std::size_t>(b) * n + lo + m] = tau;
    org_right_base[static_cast<std::size_t>(b) * n + lo + m] = org_right;
    d_base[static_cast<std::size_t>(b) * n + lo + m] = org + tau;
}

// ---------------------------------------------------------------------------
// Merge Step C: Löwner z_tilde & orthogonal eigenvector matrix U (k x k)
// ---------------------------------------------------------------------------
template <typename R>
__global__ void stedc_lowner_ztilde_kernel(
    int n, int num_nodes, const int* node_lo,
    const R* delta_base, const R* zvec_base, const R* tau_base, const int* org_right_base,
    const int* k_base, R* ztilde_base, int batchCount)
{
    const int nd = static_cast<int>(blockIdx.y);
    const int b = static_cast<int>(blockIdx.z);
    if (nd >= num_nodes || b >= batchCount) return;

    const int k = k_base[static_cast<std::size_t>(b) * num_nodes + nd];
    const int j = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (j >= k) return;

    const int lo = node_lo[nd];
    const R* const delta = delta_base + static_cast<std::size_t>(b) * n + lo;
    const R* const zvec = zvec_base + static_cast<std::size_t>(b) * n + lo;
    const R* const tau = tau_base + static_cast<std::size_t>(b) * n + lo;
    const int* const org_r = org_right_base + static_cast<std::size_t>(b) * n + lo;

    // Accumulate product, invoking frexp/ldexp only when approaching exponent limits.
    const R lo_th = (sizeof(R) == 4) ? R(1e-18) : R(1e-150);
    const R hi_th = (sizeof(R) == 4) ? R(1e18) : R(1e150);
    R prod = R(1);
    int exp_acc = 0;
    const R dj = delta[j];
    for (int m = 0; m < k; ++m) {
        const R org = delta[m + org_r[m]];
        const R diff_lm = (org - dj) + tau[m]; // lambda_m - delta_j
        if (m == j) {
            prod *= fabs(diff_lm);
        } else {
            const R diff_dm = delta[m] - dj; // delta_m - delta_j
            prod *= fabs(diff_lm) / fabs(diff_dm);
        }
        if (prod < lo_th || prod > hi_th) {
            int en = 0;
            prod = frexp(prod, &en);
            exp_acc += en;
        }
    }
    if (exp_acc != 0) {
        int en = 0;
        prod = frexp(prod, &en);
        exp_acc += en;
        if (exp_acc & 1) { prod *= R(2); --exp_acc; }
    }
    const R mag = (exp_acc != 0) ? ldexp(sqrt(prod), exp_acc / 2) : sqrt(prod);
    const R sgn = (zvec[j] >= R(0)) ? R(1) : R(-1);
    ztilde_base[static_cast<std::size_t>(b) * n + lo + j] = sgn * mag;
}

template <typename R>
__global__ void stedc_build_u_kernel(
    int n, int num_nodes, const int* node_lo,
    const R* delta_base, const R* ztilde_base, const R* tau_base, const int* org_right_base,
    const int* k_base, R* U_base, int batchCount)
{
    const int nd = static_cast<int>(blockIdx.y);
    const int b = static_cast<int>(blockIdx.z);
    if (nd >= num_nodes || b >= batchCount) return;

    const int k = k_base[static_cast<std::size_t>(b) * num_nodes + nd];
    const int m = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (m >= k) return;

    const int lo = node_lo[nd];
    const R* const delta = delta_base + static_cast<std::size_t>(b) * n + lo;
    const R* const ztilde = ztilde_base + static_cast<std::size_t>(b) * n + lo;
    const R tau_m = tau_base[static_cast<std::size_t>(b) * n + lo + m];
    const R org_m = delta[m + org_right_base[static_cast<std::size_t>(b) * n + lo + m]];
    R* const U = U_base + static_cast<std::size_t>(b) * (static_cast<std::size_t>(n) * n);

    R nrm2 = R(0);
    for (int j = 0; j < k; ++j) {
        const R denom = (delta[j] - org_m) - tau_m;
        const R v = ztilde[j] / denom;
        U[static_cast<std::size_t>(lo + j) + static_cast<std::size_t>(lo + m) * n] = v;
        nrm2 += v * v;
    }
    const R inv = (nrm2 > R(0)) ? (R(1) / sqrt(nrm2)) : R(1);
    for (int j = 0; j < k; ++j) {
        U[static_cast<std::size_t>(lo + j) + static_cast<std::size_t>(lo + m) * n] *= inv;
    }
}

template <typename R>
__global__ void stedc_copy_nodes_kernel(
    int n, int num_nodes, const int* node_lo, const int* node_hi,
    const R* src_base, R* dst_base, int batchCount)
{
    const int nd = static_cast<int>(blockIdx.x);
    const int b = static_cast<int>(blockIdx.y);
    if (nd >= num_nodes || b >= batchCount) return;
    const int lo = node_lo[nd];
    const int sz = node_hi[nd] - lo;
    const std::size_t nn = static_cast<std::size_t>(n) * n;
    const R* const src = src_base + static_cast<std::size_t>(b) * nn;
    R* const dst = dst_base + static_cast<std::size_t>(b) * nn;
    for (int idx = static_cast<int>(threadIdx.x); idx < sz * sz; idx += static_cast<int>(blockDim.x)) {
        const int r = idx % sz;
        const int c = idx / sz;
        const std::size_t off = static_cast<std::size_t>(lo + r) + static_cast<std::size_t>(lo + c) * n;
        dst[off] = src[off];
    }
}

template <typename R>
__global__ void stedc_final_sort_and_scale_kernel(
    int n, const R* anorm_base, R* d_base, R* const* Warray,
    int* perm_base, int batchCount)
{
    const int b = static_cast<int>(blockIdx.x);
    if (b >= batchCount) return;
    const R* d = d_base + static_cast<std::size_t>(b) * n;
    int* perm = perm_base + static_cast<std::size_t>(b) * n;
    sort_columns(d, perm, n);
    for (int i = static_cast<int>(threadIdx.x); i < n; i += static_cast<int>(blockDim.x))
        Warray[b][i] = d[perm[i]] * anorm_base[b];
}

template <typename R>
__global__ void stedc_fill_gemm_ptrs_kernel(
    int n, int cnt, const int* node_lo, const int* match_nd,
    R* Z_base, R* U_base, R* Ztmp_base, int batchCount,
    R** pZ, R** pU, R** pZtmp)
{
    const int idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int tot = cnt * batchCount;
    if (idx >= tot) return;
    const int b = idx / cnt;
    const int nd = match_nd[idx % cnt];
    const int lo = node_lo[nd];
    const std::size_t nn = static_cast<std::size_t>(n) * n;
    const std::size_t off = static_cast<std::size_t>(b) * nn
                          + static_cast<std::size_t>(lo) + static_cast<std::size_t>(lo) * n;
    pZ[idx] = Z_base + off;
    pU[idx] = U_base + off;
    pZtmp[idx] = Ztmp_base + off;
}

template <typename R>
__global__ void stedc_build_selected_u_kernel(
    int n, int nev, const R* delta_base, const R* ztilde_base, const R* tau_base,
    const int* org_right_base, const int* k_base, const int* perm_base, R* Usel_base,
    R** pZ, R** pUsel, R** pZtmp, R* Z_base, R* Ztmp_base, int batchCount)
{
    const int b = static_cast<int>(blockIdx.y);
    if (b >= batchCount) return;
    const int col = static_cast<int>(blockIdx.x);
    if (col >= nev) return;
    const std::size_t nn = static_cast<std::size_t>(n) * n;
    if (col == 0 && threadIdx.x == 0) {
        pZ[b] = Z_base + static_cast<std::size_t>(b) * nn;
        pUsel[b] = Usel_base + static_cast<std::size_t>(b) * (static_cast<std::size_t>(n) * nev);
        pZtmp[b] = Ztmp_base + static_cast<std::size_t>(b) * nn;
    }
    const std::size_t off = static_cast<std::size_t>(b) * n;
    const int src_col = perm_base[off + col];
    const int k = k_base[b];
    R* const dst = Usel_base + (static_cast<std::size_t>(b) * nev + col) * n;
    const int tid = static_cast<int>(threadIdx.x);
    const int nt = static_cast<int>(blockDim.x);
    if (src_col >= k) {
        // Deflated columns pass through the merge unchanged.
        for (int r = tid; r < n; r += nt) dst[r] = R(r == src_col);
        return;
    }
    const R org = delta_base[off + src_col + org_right_base[off + src_col]];
    const R tau = tau_base[off + src_col];
    R norm2 = R(0);
    for (int r = tid; r < n; r += nt) {
        const R v = r < k ? ztilde_base[off + r] / ((delta_base[off + r] - org) - tau) : R(0);
        dst[r] = v;
        norm2 += v * v;
    }
    __shared__ R partial[128];
    partial[tid] = norm2;
    __syncthreads();
    for (int stride = nt / 2; stride > 0; stride /= 2) {
        if (tid < stride) partial[tid] += partial[tid + stride];
        __syncthreads();
    }
    const R inv = partial[0] > R(0) ? R(1) / sqrt(partial[0]) : R(1);
    for (int r = tid; r < k; r += nt) dst[r] *= inv;
}

template <typename R>
__global__ void stedc_copy_cols_and_identity_perm_kernel(
    int n, int nev, const R* src_base, R* dst_base, int* perm_base, int batchCount)
{
    const int col = static_cast<int>(blockIdx.x);
    const int b = static_cast<int>(blockIdx.y);
    if (col >= nev || b >= batchCount) return;
    if (threadIdx.x == 0) perm_base[static_cast<std::size_t>(b) * n + col] = col;
    const std::size_t nn = static_cast<std::size_t>(n) * n;
    const std::size_t off = static_cast<std::size_t>(b) * nn + static_cast<std::size_t>(col) * n;
    for (int r = static_cast<int>(threadIdx.x); r < n; r += static_cast<int>(blockDim.x)) {
        dst_base[off + r] = src_base[off + r];
    }
}

} // namespace

template <typename R>
std::size_t stedc_batched_gpu_workspace_bytes(int n, int batchCount)
{
    if (n <= kLeafMax || batchCount <= 0) return 0;
    const std::size_t b = static_cast<std::size_t>(batchCount);
    const std::size_t nn = static_cast<std::size_t>(n);
    const std::size_t max_nodes = 2 * ((nn + kLeafMax - 1) / kLeafMax); // strictly >= max leaves of balanced mid-split tree
    const std::size_t max_gemm = b * max_nodes;

    std::size_t total = 0;
    total += st_align256(b * nn * nn * sizeof(R));         // d_Ztmp
    total += st_align256(b * nn * nn * sizeof(R));         // d_U
    total += st_align256(b * nn * sizeof(R));              // d_delta
    total += st_align256(b * nn * sizeof(R));              // d_zvec
    total += st_align256(b * nn * sizeof(R));              // d_ztilde
    total += st_align256(b * nn * sizeof(R));              // d_tau
    total += st_align256(b * nn * sizeof(int));            // d_org_right
    total += st_align256(b * max_nodes * sizeof(R));       // d_rho_eff
    total += st_align256(b * max_nodes * sizeof(R));       // d_rho_cut
    total += st_align256(b * max_nodes * sizeof(int));     // d_sign_cut
    total += st_align256(b * max_nodes * sizeof(int));     // d_k
    total += st_align256(b * sizeof(R));                   // d_anorm
    total += st_align256(6 * max_nodes * sizeof(int));     // tree metadata (leaf_lo/hi, node_lo/mid/hi/cut)
    total += st_align256(max_nodes * sizeof(int));         // cut_pos
    total += st_align256(3 * max_gemm * sizeof(void*));    // pZ, pU, pZtmp
    return total;
}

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
    std::size_t ws_bytes)
{
    auto* const stream = static_cast<gpuStream_t>(handle->stream);
    const MergeTree tree = build_merge_tree(n);
    const int num_leaves = tree.num_leaves;
    const int num_cuts = num_leaves - 1;

    const std::size_t b = static_cast<std::size_t>(batchCount);
    const std::size_t nn = static_cast<std::size_t>(n);
    const std::size_t max_nodes = 2 * ((nn + kLeafMax - 1) / kLeafMax);
    const std::size_t max_gemm = b * max_nodes;

    char* cur = static_cast<char*>(ws);
    auto carve = [&](std::size_t bytes) -> char* {
        char* p = cur;
        cur += st_align256(bytes);
        return p;
    };

    R* const d_Ztmp = reinterpret_cast<R*>(carve(b * nn * nn * sizeof(R)));
    R* const d_U = reinterpret_cast<R*>(carve(b * nn * nn * sizeof(R)));
    R* const d_delta = reinterpret_cast<R*>(carve(b * nn * sizeof(R)));
    R* const d_zvec = reinterpret_cast<R*>(carve(b * nn * sizeof(R)));
    R* const d_ztilde = reinterpret_cast<R*>(carve(b * nn * sizeof(R)));
    R* const d_tau = reinterpret_cast<R*>(carve(b * nn * sizeof(R)));
    int* const d_org_r = reinterpret_cast<int*>(carve(b * nn * sizeof(int)));
    R* const d_rho_eff = reinterpret_cast<R*>(carve(b * max_nodes * sizeof(R)));
    R* const d_rho_cut = reinterpret_cast<R*>(carve(b * max_nodes * sizeof(R)));
    int* const d_sign_cut = reinterpret_cast<int*>(carve(b * max_nodes * sizeof(int)));
    int* const d_k = reinterpret_cast<int*>(carve(b * max_nodes * sizeof(int)));
    R* const d_anorm = reinterpret_cast<R*>(carve(b * sizeof(R)));
    int* const d_tree = reinterpret_cast<int*>(carve(6 * max_nodes * sizeof(int)));
    int* const d_cut_pos = reinterpret_cast<int*>(carve(max_nodes * sizeof(int)));
    R** const pZ = reinterpret_cast<R**>(carve(3 * max_gemm * sizeof(void*)));
    R** const pU = pZ + max_gemm;
    R** const pZtmp = pU + max_gemm;
    assert(ws != nullptr && static_cast<std::size_t>(cur - static_cast<char*>(ws)) <= ws_bytes);
    (void)ws_bytes;

    // Internal cut positions in sorted order are tree.leaf_hi[0..num_cuts-1].
    auto find_cut = [&](int mid) -> int {
        for (int i = 0; i < num_cuts; ++i) if (tree.leaf_hi[i] == mid) return i;
        return 0;
    };

    GPU_CHECK(gpuMemsetAsync(infoArray, 0, b * sizeof(int), stream));
    GPU_CHECK(gpuMemsetAsync(d_Ztri, 0, b * nn * nn * sizeof(R), stream));
    GPU_CHECK(gpuMemcpyAsync(d_cut_pos, tree.leaf_hi, std::max(1, num_cuts) * sizeof(int), gpuMemcpyHostToDevice, stream));
    GPU_CHECK(gpuMemcpyAsync(d_tree, tree.leaf_lo, num_leaves * sizeof(int), gpuMemcpyHostToDevice, stream));
    GPU_CHECK(gpuMemcpyAsync(d_tree + max_nodes, tree.leaf_hi, num_leaves * sizeof(int), gpuMemcpyHostToDevice, stream));

    // 1. Scale tridiagonal matrix and apply Cuppen rank-1 diagonal subtractions at all cuts.
    stedc_scale_and_split_kernel<R><<<static_cast<unsigned>(batchCount), 1, 0, stream>>>(
        n, num_cuts, d_cut_pos, d_d, d_e, d_anorm, d_rho_cut, d_sign_cut, batchCount);
    GPU_CHECK(gpuGetLastError());

    // 2. Solve all leaves in parallel in LDS.
    stedc_leaves_kernel<R, kLeafMax><<<dim3(num_leaves, batchCount, 1), 128, 0, stream>>>(
        n, num_leaves, d_tree, d_tree + max_nodes, d_d, d_e, d_Ztri, infoArray, batchCount);
    GPU_CHECK(gpuGetLastError());

    // 3. Bottom-up merge levels (depth-1 down to 0) without host heap allocation.
    const R one(1), zero(0);
    int h_nlo[kMaxLevelNodes], h_nmid[kMaxLevelNodes], h_nhi[kMaxLevelNodes], h_ncut[kMaxLevelNodes];
    int h_match_nd[kMaxLevelNodes];
    for (int lv = tree.depth - 1; lv >= 0; --lv) {
        int num_nodes = 0;
        collect_level_rec(0, n, 0, lv, h_nlo, h_nmid, h_nhi, num_nodes);
        int sz_lo = 1 << 30, sz_hi = 0;
        for (int i = 0; i < num_nodes; ++i) {
            h_ncut[i] = find_cut(h_nmid[i]);
            const int sz = h_nhi[i] - h_nlo[i];
            sz_lo = std::min(sz_lo, sz);
            sz_hi = std::max(sz_hi, sz);
        }
        int* const d_lo = d_tree;
        int* const d_mid = d_tree + max_nodes;
        int* const d_hi = d_tree + 2 * max_nodes;
        int* const d_ci = d_tree + 3 * max_nodes;
        GPU_CHECK(gpuMemcpyAsync(d_lo, h_nlo, num_nodes * sizeof(int), gpuMemcpyHostToDevice, stream));
        GPU_CHECK(gpuMemcpyAsync(d_mid, h_nmid, num_nodes * sizeof(int), gpuMemcpyHostToDevice, stream));
        GPU_CHECK(gpuMemcpyAsync(d_hi, h_nhi, num_nodes * sizeof(int), gpuMemcpyHostToDevice, stream));
        GPU_CHECK(gpuMemcpyAsync(d_ci, h_ncut, num_nodes * sizeof(int), gpuMemcpyHostToDevice, stream));

        // 3a. Deflate & permute active columns to front [0..k-1].
        // A level can straddle the shared-memory sort cutoff.
        const auto sort_smem = std::max(sort_bytes<R>(sz_lo), sort_bytes<R>(sz_hi));
        stedc_deflate_kernel<R><<<dim3(num_nodes, batchCount, 1), 128, sort_smem, stream>>>(
            n, num_nodes, d_lo, d_mid, d_hi, d_ci, num_cuts,
            d_rho_cut, d_sign_cut, d_d, d_Ztri, d_Ztmp,
            d_delta, d_zvec, d_rho_eff, d_k, d_perm, d_U, batchCount);
        GPU_CHECK(gpuGetLastError());

        // 3b. Give each large secular equation a full logical warp.
        const unsigned sx = static_cast<unsigned>((sz_hi + 127) / 128);
        if (sz_hi >= 128) {
            stedc_secular_kernel<R, 32><<<dim3((sz_hi + 3) / 4, num_nodes, batchCount), 128, 0, stream>>>(
                n, num_nodes, d_lo, d_hi, d_delta, d_zvec, d_rho_eff, d_k, d_d, d_tau, d_org_r, batchCount);
        } else {
            stedc_secular_kernel<R, 1><<<dim3(sx, num_nodes, batchCount), 128, 0, stream>>>(
                n, num_nodes, d_lo, d_hi, d_delta, d_zvec, d_rho_eff, d_k, d_d, d_tau, d_org_r, batchCount);
        }
        GPU_CHECK(gpuGetLastError());

        // 3c. Löwner weights for the full active spectrum.
        stedc_lowner_ztilde_kernel<R><<<dim3(sx, num_nodes, batchCount), 128, 0, stream>>>(
            n, num_nodes, d_lo, d_delta, d_zvec, d_tau, d_org_r, d_k, d_ztilde, batchCount);
        GPU_CHECK(gpuGetLastError());

        // 3d. BLAS-3 gemmBatched merge; at root (lv == 0) with nev < n, sort first and multiply only nev columns.
        const bool trunc_root = (lv == 0 && num_nodes == 1 && nev > 0 && nev < n && opt_u_sel != nullptr);
        if (trunc_root) {
            stedc_final_sort_and_scale_kernel<R><<<static_cast<unsigned>(batchCount), 128, sort_bytes<R>(n), stream>>>(
                n, d_anorm, d_d, Warray, d_perm, batchCount);
            GPU_CHECK(gpuGetLastError());
            // All secular roots enter the Löwner product, but only the requested
            // columns need to be formed and normalized for the final GEMM.
            stedc_build_selected_u_kernel<R><<<dim3(nev, batchCount), 128, 0, stream>>>(
                n, nev, d_delta, d_ztilde, d_tau, d_org_r, d_k, d_perm, opt_u_sel, pZ, pU, pZtmp, d_Ztri, d_Ztmp, batchCount);
            GPU_CHECK(gpuGetLastError());
            blas_impl::gemmBatched_run<DdlaBackend::GPU, R>(
                handle, 'N', 'N', n, nev, n, one, pZ, n, pU, n, zero, pZtmp, n, batchCount);
            stedc_copy_cols_and_identity_perm_kernel<R><<<dim3(static_cast<unsigned>(nev), static_cast<unsigned>(batchCount), 1), 256, 0, stream>>>(
                n, nev, d_Ztmp, d_Ztri, d_perm, batchCount);
            GPU_CHECK(gpuGetLastError());
            return;
        }
        stedc_build_u_kernel<R><<<dim3(sx, num_nodes, batchCount), 128, 0, stream>>>(
            n, num_nodes, d_lo, d_delta, d_ztilde, d_tau, d_org_r, d_k, d_U, batchCount);
        GPU_CHECK(gpuGetLastError());

        const int n_sizes = (sz_hi == sz_lo) ? 1 : 2;
        const int sizes[2] = {sz_lo, sz_hi};
        for (int si = 0; si < n_sizes; ++si) {
            int* const d_match_nd = d_tree + (4 + si) * max_nodes;
            const int want = sizes[si];
            int cnt = 0;
            for (int i = 0; i < num_nodes; ++i)
                if (h_nhi[i] - h_nlo[i] == want) h_match_nd[cnt++] = i;
            const int tot = cnt * batchCount;
            if (tot <= 0) continue;
            GPU_CHECK(gpuMemcpyAsync(d_match_nd, h_match_nd, cnt * sizeof(int), gpuMemcpyHostToDevice, stream));
            const unsigned fgrid = static_cast<unsigned>((tot + 255) / 256);
            stedc_fill_gemm_ptrs_kernel<R><<<fgrid, 256, 0, stream>>>(
                n, cnt, d_lo, d_match_nd, d_Ztri, d_U, d_Ztmp, batchCount, pZ, pU, pZtmp);
            GPU_CHECK(gpuGetLastError());
            blas_impl::gemmBatched_run<DdlaBackend::GPU, R>(
                handle, 'N', 'N', want, want, want, one, pZ, n, pU, n, zero, pZtmp, n, tot);
        }
        // Copy only merged diagonal blocks back into d_Ztri (preserves untouched leaves in non-pow2 trees).
        stedc_copy_nodes_kernel<R><<<dim3(num_nodes, batchCount, 1), 256, 0, stream>>>(
            n, num_nodes, d_lo, d_hi, d_Ztmp, d_Ztri, batchCount);
        GPU_CHECK(gpuGetLastError());
    }

    // 4. Final sort and scale eigenvalues into Warray (pack_zrow_kernel gathers by d_perm).
    stedc_final_sort_and_scale_kernel<R><<<static_cast<unsigned>(batchCount), 128, sort_bytes<R>(n), stream>>>(
        n, d_anorm, d_d, Warray, d_perm, batchCount);
    GPU_CHECK(gpuGetLastError());
}

template std::size_t stedc_batched_gpu_workspace_bytes<float>(int, int);
template std::size_t stedc_batched_gpu_workspace_bytes<double>(int, int);
template void stedc_batched_gpu_launch<float>(
    const DdlaHandle_t&, int, int, float*, float*, float*, float*, float* const*, int*, int*, int, void*, std::size_t);
template void stedc_batched_gpu_launch<double>(
    const DdlaHandle_t&, int, int, double*, double*, double*, double*, double* const*, int*, int*, int, void*, std::size_t);

#endif // DDLA_HAS_GPU

} // namespace lapack_impl
} // namespace ddla
