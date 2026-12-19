#include <ddla/ddla.h>
#include <ddla/ddla_vector.h>

#include "check_agree.h"
#include "ddla_desc.h"
#include "helpers.h"
#include "QR/qr_driver_workspace.h"
#include "QR/qr_tau.h"
#include "require_backend.h"
#include "PBLAS/ptrtrs_impl.h"
#include "BLAS/blas_impl.h"
#include "SVD/svd_workspace.h"
#include "instantiate.h"

#include <algorithm>
#include <cassert>
#include <complex>
#include <vector>

namespace ddla {
namespace qr_impl {

template <DdlaBackend Backend, typename T>
void pgeqrs_check(const DdlaHandle_t& handle, int m, int n, int nrhs,
                  const T* A, const int* descA, const T* tau,
                  const T* B, const int* descB)
{
    detail::agree_check(handle, "pgeqrs", [&](detail::Agree&) {
        detail::require_backend<Backend>(handle, "pgeqrs");
        check_desc(descA, handle);
        check_desc(descB, handle);
        if (m < 0 || n < 0 || n > m || nrhs < 0)
            throw std::invalid_argument("pgeqrs: require m >= n >= 0 and nrhs >= 0");
        if (m > descA[DDLA_M_] || n > descA[DDLA_N_] ||
            m > descB[DDLA_M_] || nrhs > descB[DDLA_N_])
            throw std::invalid_argument("pgeqrs: dimensions exceed the descriptors");
        if (descA[DDLA_MB_] != descA[DDLA_NB_] ||
            descA[DDLA_MB_] != descB[DDLA_MB_] ||
            descA[DDLA_RSRC_] != descB[DDLA_RSRC_])
            throw std::invalid_argument("pgeqrs: A needs square blocks and B needs A's row distribution");
        if (n == 0 || nrhs == 0) return;

        const int ar = num_loc(m, descA[DDLA_MB_], handle->myprow_, descA[DDLA_RSRC_], handle->nprows_);
        const int ac = num_loc(n, descA[DDLA_NB_], handle->mypcol_, descA[DDLA_CSRC_], handle->npcols_);
        const int bc = num_loc(nrhs, descB[DDLA_NB_], handle->mypcol_, descB[DDLA_CSRC_], handle->npcols_);
        if ((ar && ac && !A) || (ac && !tau) || (ar && bc && !B))
            throw std::invalid_argument("pgeqrs: null active input or output");
        if (detail::matrix_overlaps(A, descA[DDLA_LLD_], ar, ac,
                                    B, descB[DDLA_LLD_], ar, bc) ||
            detail::matrix_overlaps(tau, std::max(1, ac), ac, 1,
                                    B, descB[DDLA_LLD_], ar, bc))
            throw std::invalid_argument("pgeqrs: B must be disjoint from A and tau");
    });
    int signature[17] = {m, n, nrhs};
    detail::descriptor_signature(signature + 3, descA);
    detail::descriptor_signature(signature + 10, descB);
    detail::agree_signature(handle, "pgeqrs", signature);
}

template <typename T>
void pgeqrs_workspace_size(const DdlaHandle_t& handle, int m, int n, int nrhs,
                           const int* descA, const int* descB,
                           std::size_t* backend_bytes, std::size_t* host_bytes)
{
    *backend_bytes = *host_bytes = 0;
    if (n == 0 || nrhs == 0) return;
    if (handle->nprocs == 1) {
        *backend_bytes = (handle->backend == DdlaBackend::GPU) ? detail::padded_bytes<T>(n) : 0;
        return;
    }
    const auto apply = spectral_impl::punmbr_geometry(handle, handle->backend, 'Q', 'L', 'C',
                                                      m, nrhs, n, descA, descB);
    std::size_t apply_backend = 0, apply_host = 0, solve_backend = 0, solve_host = 0;
    spectral_impl::punmbr_workspace_size<T>(handle, apply, &apply_backend, &apply_host);
    ptrtrs_impl::ptrtrs_workspace_size<T>(handle, 'L', 'N', n, nrhs, descA, descB,
                                          &solve_backend, &solve_host);
    *backend_bytes = std::max(apply_backend, solve_backend);
    *host_bytes = detail::padded_bytes<T>(n) + std::max(apply_host, solve_host);
}

// Least squares min ||A X - B||_F from A = Q [R; 0]:
//   1. apply_orthogonal_transpose: B <- Q^H B
//   2. solve_upper_triangular:     R X = B(0:n, :)
template <DdlaBackend Backend, typename T>
class DistributedLeastSquares {
    const DdlaHandle_t& handle_;
    const int m_, n_, nrhs_;
    const T* const A_;
    const int* const descA_;
    const T* const tau_;
    T* const B_;
    const int* const descB_;
    int& info_;
    char* backend_work_;
    const std::size_t backend_bytes_;
    T* full_tau_ = nullptr;
    char* scratch_host_ = nullptr;
    std::size_t scratch_host_bytes_ = 0;

public:
    DistributedLeastSquares(const DdlaHandle_t& handle, int m, int n, int nrhs,
                            const T* A, const int* descA, const T* tau,
                            T* B, const int* descB, int& info,
                            void* backend_work, std::size_t backend_bytes,
                            void* host_work, std::size_t host_bytes)
        : handle_(handle), m_(m), n_(n), nrhs_(nrhs),
          A_(A), descA_(descA), tau_(tau), B_(B), descB_(descB), info_(info),
          backend_work_(static_cast<char*>(backend_work)), backend_bytes_(backend_bytes)
    {
        if (handle_->nprocs > 1) {
            char* hw = static_cast<char*>(host_work);
            full_tau_ = detail::take<T>(hw, n_);
            const std::size_t tau_bytes = static_cast<std::size_t>(hw - static_cast<char*>(host_work));
            assert(tau_bytes <= host_bytes);
            scratch_host_ = hw;
            scratch_host_bytes_ = host_bytes - tau_bytes;
            std::fill(full_tau_, full_tau_ + n_, T(0));
        }
    }

    void apply_orthogonal_transpose()
    {
        if (handle_->nprocs == 1) {
            const T* factors = tau_;
            if constexpr (Backend == DdlaBackend::GPU) {
                char* bw = backend_work_;
                T* const device_tau = detail::take<T>(bw, n_);
                assert(static_cast<std::size_t>(bw - backend_work_) <= backend_bytes_);
                DDLA_CHECK(ddlaMemcpy(handle_, device_tau, tau_, std::size_t(n_) * sizeof(T)));
                factors = device_tau;
            }
            ormqr<Backend, T>(handle_, 'L', 'C', m_, nrhs_, n_,
                              A_, descA_[DDLA_LLD_], factors, B_, descB_[DDLA_LLD_], info_);
            return;
        }
        replicate_tau(handle_, n_, descA_[DDLA_NB_], descA_[DDLA_CSRC_], tau_, full_tau_);
        const auto apply = spectral_impl::punmbr_geometry(handle_, Backend, 'Q', 'L', 'C',
                                                          m_, nrhs_, n_, descA_, descB_);
        spectral_impl::punmbr_run<Backend, T>(handle_, apply, A_, descA_, full_tau_, B_, descB_, info_,
                                             backend_work_, backend_bytes_,
                                             scratch_host_, scratch_host_bytes_);
    }

    void solve_upper_triangular()
    {
        if (info_) return;
        if (handle_->nprocs == 1) {
            blas_impl::trsm_run<Backend, T>(handle_, 'L', 'U', 'N', 'N', n_, nrhs_, T(1),
                                            const_cast<T*>(A_), descA_[DDLA_LLD_],
                                            B_, descB_[DDLA_LLD_]);
            return;
        }
        // ptrtrs reads A, although its existing interface accepts a mutable pointer.
        ptrtrs_impl::ptrtrs_run<Backend, T>(handle_, 'L', 'U', 'N', 'N', n_, nrhs_,
                                           const_cast<T*>(A_), descA_, B_, descB_,
                                           backend_work_, backend_bytes_,
                                           scratch_host_, scratch_host_bytes_);
    }
};

template <DdlaBackend Backend, typename T>
void pgeqrs_run(const DdlaHandle_t& handle, int m, int n, int nrhs,
                const T* A, const int* descA, const T* tau,
                T* B, const int* descB, int& info,
                void* backend_work, std::size_t backend_bytes,
                void* host_work, std::size_t host_bytes)
{
    if (n == 0 || nrhs == 0) return;
    DistributedLeastSquares<Backend, T> solver(handle, m, n, nrhs, A, descA, tau, B, descB, info,
                                               backend_work, backend_bytes, host_work, host_bytes);
    try {
        solver.apply_orthogonal_transpose();
        solver.solve_upper_triangular();
        DDLA_CHECK(ddlaSynchronize(handle));
    } catch (...) {
        if constexpr (Backend == DdlaBackend::GPU)
            try { (void)ddlaSynchronize(handle); } catch (...) {}
        throw;
    }
}

} // namespace qr_impl

template <DdlaBackend Backend, typename T>
void pgeqrs(const DdlaHandle_t& handle, int m, int n, int nrhs,
            const T* A, const int* descA, const T* tau,
            T* B, const int* descB, int& info)
{
    info = 0;
    qr_impl::pgeqrs_check<Backend>(handle, m, n, nrhs, A, descA, tau, B, descB);
    if (n == 0 || nrhs == 0) return;

    qr_impl::QrDriverWorkspace ws(handle, "pgeqrs workspace preparation",
        [&](std::size_t* backend_bytes, std::size_t* host_bytes) {
            qr_impl::pgeqrs_workspace_size<T>(handle, m, n, nrhs, descA, descB,
                                              backend_bytes, host_bytes);
        });
    qr_impl::pgeqrs_run<Backend, T>(handle, m, n, nrhs, A, descA, tau, B, descB, info,
                                    ws.backend.data(), ws.backend.size(),
                                    ws.host.data(), ws.host.size());
}

#define INSTANTIATE_PGEQRS(BACKEND, TYPE) \
    template void pgeqrs<BACKEND, TYPE>(const DdlaHandle_t&, int, int, int, \
        const TYPE*, const int*, const TYPE*, TYPE*, const int*, int&)

DDLA_FOR_EACH_BACKEND_TYPE(INSTANTIATE_PGEQRS)
#undef INSTANTIATE_PGEQRS

} // namespace ddla
