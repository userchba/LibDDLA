#ifndef DDLA_KRYLOV_PROJECTION_H
#define DDLA_KRYLOV_PROJECTION_H

#include "krylov_operator.h"
#include "pheevd_driver.h"
#include <numeric>
#include <optional>

namespace ddla::spectral_impl::krylov {

// Rayleigh-Ritz for the Hermitian operator B = A or (A-sigma I)^(-1).
// Store both q-by-q matrices block cyclically. Accumulate and redistribute
// their columns in small panels, including when q approaches n.
template<DdlaBackend B, class T>
class Projection {
    using R = typename real_type<T>::type;
    const DdlaHandle_t h;
    const Plan& p;
    Desc desc{};
    int nr, nc, nb;
    std::vector<T> local, panel;
    std::vector<int> order;
    std::vector<R> eigenvalues;
    ddla::vector<T> gram, rotation;
    PheevdDriverPlan plan;
    std::optional<PheevdDriverResources<T>> resources;
    PheevdDriverWorkspace sizes;
    ddla::vector<char> backend;
    std::vector<char> host;

    // A panel is either deposited in the distributed lower triangle or
    // extracted from the distributed Schur vectors in requested order.
    void transfer(int first, int width, bool extract) {
        const int ld = desc[DDLA_LLD_];
        for (int j = 0; j < width; ++j) {
            const int global = extract ? order[first+j] : first+j;
            if (indxg2p(global, nb, 0, h->npcols_) != h->mypcol_) continue;
            const int col = indxg2l(global, nb, h->npcols_);
            for (int i = 0; i < nr; ++i) {
                const int row = indxl2g(i, nb, h->myprow_, 0, h->nprows_);
                T& entry = local[i+std::size_t(col)*ld];
                T& value = panel[row+std::size_t(j)*p.q];
                if (extract) value = entry;
                else entry = row == global ? T(std::real(value)) : value;
            }
        }
    }

    void prioritize() {
        if (!h->myid) {
            std::iota(order.begin(), order.end(), 0);
            std::sort(order.begin(), order.end(), [&](int i, int j) {
                const R a = eigenvalues[i], b = eigenvalues[j];
                if (a == b) return i < j;
                if (p.which == Which::LA) return a > b;
                if (p.which == Which::SA) return a < b;
                // For the inverse, the largest |mu| is closest to sigma.
                if (std::abs(a) != std::abs(b)) return std::abs(a) > std::abs(b);
                return a < b;
            });
        }
        MPI_CHECK(MPI_Bcast(order.data(), p.q, MPI_INT, 0, h->comm));
    }

public:
    Projection(const DdlaHandle_t& handle, const Plan& input)
        : h(handle), p(input), panel(std::size_t(p.q)*p.block), order(p.q),
          eigenvalues(p.q), gram(h), rotation(h), backend(h) {
        nb = std::max(1, std::min(p.a[DDLA_MB_], p.q/h->nprocs));
        DDLA_CHECK(ddlaDescInit(desc.data(), h, p.q, p.q, nb, nb, 0, 0));
        nr = num_loc(p.q, nb, h->myprow_, 0, h->nprows_);
        nc = num_loc(p.q, nb, h->mypcol_, 0, h->npcols_);
        local.resize(std::max<std::size_t>(1, std::size_t(desc[DDLA_LLD_])*nc));
        gram.resize(local.size());
        rotation.resize(local.size());
    }

    void prepare() {
        const auto route = h->nprocs == 1 ? detail::PheevdRoute::Local : detail::PheevdRoute::OneStage;
        plan = pheevd_driver_check<B,T>(h, route, 'V', 'L', p.q, p.q, gram.data(), desc.data(),
            eigenvalues.data(), rotation.data(), desc.data(), nullptr);
        if (plan.one) {
            // As for Chebyshev projection, bound D&C leaves by a rank share.
            auto& leaf = plan.one->vectors.leaf;
            const int minimum = (p.q & (p.q-1)) ? 2 : 1;
            const int share = int(std::ceil(std::sqrt(double(h->nprocs))));
            leaf = std::min(std::max(leaf, minimum), std::max(minimum, p.q/share));
        }
        detail::agree_local(h, "krylov projection resources", [&] {
            resources.emplace(h, plan);
            sizes = pheevd_driver_workspace_size<T>(h, plan, *resources, gram.data(), eigenvalues.data());
            backend.resize(sizes.backend_bytes);
            host.resize(sizes.host_bytes);
        });
    }

    int rotate(const T* v, const T* bv, int keep, T* next) {
        for (int j = 0; j < p.q; j += p.block) {
            const int width = std::min(p.block, p.q-j);
            if (p.local)
                blas_impl::gemm_run<DdlaBackend::CPU,T>(h, 'C', 'N', p.q, width, p.local,
                    T(1), v, p.ld, bv+std::size_t(j)*p.ld, p.ld, T(0), panel.data(), p.q);
            else std::fill_n(panel.data(), p.q*width, T(0));
            sum(h, panel.data(), p.q*width);
            for (int i = 0; i < p.q*width; ++i)
                if (!std::isfinite(std::abs(panel[i]))) return 2;
            transfer(j, width, false);
        }
        detail::agree_local(h, "krylov projection upload", [&] {
            DDLA_CHECK(ddlaMemcpy(h, gram.data(), local.data(), sizeof(T)*local.size()));
            DDLA_CHECK(ddlaSynchronize(h));
        });
        int info = 0;
        pheevd_driver_run<B,T>(h, plan, *resources, sizes, gram.data(), eigenvalues.data(),
            rotation.data(), info, backend.data(), backend.size(), host.data(), host.size());
        MPI_CHECK(MPI_Allreduce(MPI_IN_PLACE, &info, 1, MPI_INT, MPI_MAX, h->comm));
        if (info) return 5;
        for (R value : eigenvalues) if (!std::isfinite(value)) return 5;
        prioritize();
        detail::agree_local(h, "krylov projected vectors", [&] {
            DDLA_CHECK(ddlaMemcpy(h, local.data(), rotation.data(), sizeof(T)*local.size()));
            DDLA_CHECK(ddlaSynchronize(h));
        });
        for (int j = 0; j < keep; j += p.block) {
            const int width = std::min(p.block, keep-j);
            std::fill_n(panel.data(), p.q*width, T(0));
            transfer(j, width, true);
            sum(h, panel.data(), p.q*width);
            if (p.local)
                blas_impl::gemm_run<DdlaBackend::CPU,T>(h, 'N', 'N', p.local, width, p.q,
                    T(1), v, p.ld, panel.data(), p.q, T(0), next+std::size_t(j)*p.ld, p.ld);
        }
        return 0;
    }
};
}
#endif
