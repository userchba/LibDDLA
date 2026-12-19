#include "helpers.h"
#include <ddla/ddla.h>
#include <ddla/ddla_vector.h>
#include "ddla_connector.h"
#include "pheevd_one_stage.h"
#include "one_stage_workspace.h"
#include "PBLAS/pblas_workspace.h"
#include "phetrd_impl.h"
#include "phetrd_cpu_avx2.h"
#include "punmtr_trd_impl.h"
#include "check_agree.h"
#include "plan_util.h"
#include "ddla_stream.h"
#include "ddla_desc.h"
#include "Eigensolver/pheevd_alias.h"
#include "Eigensolver/eig_params.h"
#include "host_threads.h"
#include "Eigensolver/pheevd_uplo.h"
#include "matrix_transfer.h"
#include "Eigensolver/pherm_complete_workspace.h"
#include "instantiate.h"
#include <algorithm>
#include <array>
#include <cassert>
#include <climits>
#include <cmath>
#include <cstring>
#include <complex>
#include <optional>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace ddla { namespace detail {
template <DdlaBackend B, class T>
static void one_stage_driver(const DdlaHandle_t& h, char job, char uplo, int n, T* a, const int* da,
                     typename real_type<T>::type* eval, T* z, const int* dz, int& info,
                     OneStageTimes* times, int nev, bool stored_only,
                     std::optional<double> target = std::nullopt) {
    info = 0;
    const auto p = spectral_impl::one_stage_check<T>(h, B, job, uplo, n, a, da, eval, z, dz, nev, stored_only, target);
    if (times)
        *times = {};
    if (!p.n)
        return;
    // size, allocation and resources may fail on one rank only: agree before the collective run
    std::size_t backend_bytes = 0, host_bytes = 0;
    ddla::vector<char> backend_work(h);
    std::vector<char> host_work;
    std::optional<spectral_impl::OneStageResources> resources;
    agree_check(h,"pheevd_one_stage allocation",[&](Agree&) {
        spectral_impl::one_stage_workspace_size<T>(h, p, &backend_bytes, &host_bytes);
        backend_work.resize(backend_bytes);
        host_work.resize(host_bytes);
        resources.emplace(h, p);
    });
    spectral_impl::one_stage_run<B, T>(h, p, *resources, a, eval, z, info, times, backend_work.data(),
                                       backend_bytes, host_work.data(), host_bytes);
}

template <DdlaBackend B, class T>
void pheevd_one_stage_timed(const DdlaHandle_t& h, char job, char uplo, int n, T* a, const int* da,
                            typename real_type<T>::type* eval, T* z, const int* dz, int& info,
                            OneStageTimes* times, int nev) {
    one_stage_driver<B, T>(h, job, uplo, n, a, da, eval, z, dz, info, times, nev, false);
}

} // namespace detail

namespace spectral_impl {
template <class T>
OneStagePlan one_stage_check(const DdlaHandle_t& h, DdlaBackend backend, char job,
                             char uplo, int n, const T* a, const int* da,
                             const typename real_type<T>::type* eval, const T* z, const int* dz, int nev,
                             bool stored_only, std::optional<double> target) {
    using R = typename real_type<T>::type;
    if (job == 'V' && nev == 0) job = 'N';
    auto p = detail::agree_check(h, "pheevd_one_stage", [&](detail::Agree&) {
        if (!h)
            throw std::invalid_argument("pheevd_one_stage: null handle");
        if (ddlaGetBackend(h) != backend || n < 0 || nev < 0 || nev > n || (job != 'N' && job != 'V') ||
            (uplo != 'U' && uplo != 'L'))
            throw std::invalid_argument("pheevd_one_stage: invalid arguments");
        if (target && !std::isfinite(*target))
            throw std::invalid_argument("pheevd_target: target must be finite");
        const auto check_layout = [&](const int* d) {
            if (d && (static_cast<long long>(d[DDLA_MB_]) * h->nprows_ > INT_MAX ||
                      static_cast<long long>(d[DDLA_NB_]) * h->npcols_ > INT_MAX))
                throw std::invalid_argument("pheevd_one_stage: descriptor block cycle exceeds int");
            check_desc(d, h);
        };
        check_layout(da);
        if (da[DDLA_MB_] != da[DDLA_NB_] || da[DDLA_RSRC_] != 0 || da[DDLA_CSRC_] != 0 || n > da[DDLA_M_] ||
            n > da[DDLA_N_] || n > INT_MAX / 2)
            throw std::invalid_argument(
                "pheevd_one_stage: requires square source-zero blocks and valid extent");
        const bool empty_target = target && !nev;
        if (n && !empty_target && !eval)
            throw std::invalid_argument("pheevd_one_stage: missing eigenvalues");
        OneStagePlan result;
        result.backend = backend;
        result.communication = ddlaGetCommunication(h);
        result.job = job;
        result.uplo = uplo;
        result.stored_only = stored_only;
        result.n = empty_target ? 0 : n;
        result.nev = nev;
        ddlaGetGridDims(h, result.pr, result.pc);
        ddlaGetGridCoords(h, result.mr, result.mc);
        std::copy(da, da + DDLA_DLEN_, result.a.begin());
        if (empty_target) return result;
        const int ar = num_loc(n, da[DDLA_MB_], result.mr, 0, result.pr),
                  ac = num_loc(n, da[DDLA_NB_], result.mc, 0, result.pc);
        if (ar > 0 && ac > 0 && !a)
            throw std::invalid_argument("pheevd_one_stage: missing active input");
        if (target && detail::matrix_overlaps(a, da[DDLA_LLD_], ar, ac, eval, nev, nev, 1))
            throw std::invalid_argument("pheevd_target: A and w overlap");
        if (job == 'V') {
            check_layout(dz);
            if (dz[DDLA_MB_] != da[DDLA_MB_] || dz[DDLA_RSRC_] != 0 || n > dz[DDLA_M_] || nev > dz[DDLA_N_])
                throw std::invalid_argument("pheevd_one_stage: incompatible output rows");
            const int zr = num_loc(n, dz[DDLA_MB_], result.mr, dz[DDLA_RSRC_], result.pr);
            const int zc = num_loc(nev, dz[DDLA_NB_], result.mc, dz[DDLA_CSRC_], result.pc);
            if (zr > 0 && zc > 0 && !z)
                throw std::invalid_argument("pheevd_one_stage: missing active output");
            if (target && detail::matrix_overlaps(z, dz[DDLA_LLD_], zr, zc, eval, nev, nev, 1))
                throw std::invalid_argument("pheevd_target: Z and w overlap");
            std::copy(dz, dz + DDLA_DLEN_, result.z.begin());
            result.z[DDLA_M_] = n;
            result.z[DDLA_N_] = nev;
            if (!stored_only) {
                const auto ab = detail::reflector_active_span<T>(ar, ac, da[DDLA_LLD_]);
                const auto zb = detail::reflector_active_span<T>(zr, zc, dz[DDLA_LLD_]);
                result.backup = detail::memory_overlaps(a, ab, z, zb);
                result.redirect_output = result.backup && zc < ac;
                result.saved_elements = result.backup ? std::size_t(ar) * std::min(ac, zc) : 0;
                result.saved = result.redirect_output ? result.z : result.a;
                result.saved[DDLA_M_] = n;
                result.saved[DDLA_N_] = result.redirect_output ? nev : n;
                result.saved[DDLA_LLD_] = std::max(1, ar);
            }
            result.output_scratch = detail::output_scratch_elements(h, n, a, da, z, dz, nev);
            result.tridiagonal_vectors = result.z;
            result.tridiagonal_vectors[DDLA_LLD_] =
                std::is_same<T, R>::value && !result.redirect_output ? dz[DDLA_LLD_] : std::max(1, zr);
        }
        return result;
    });
    int sig[27] = {n, job, uplo, int(backend), h->nprows_, h->npcols_};
    sig[20] = nev;
    sig[21] = int(stored_only);
    sig[22] = int(target.has_value());
    sig[23] = sizeof(T);
    sig[24] = int(std::is_arithmetic_v<T>);
    static_assert(sizeof(double) == 2*sizeof(int), "unexpected scalar size");
    if (target && *target != 0) std::memcpy(sig + 25, &*target, sizeof(double));
    detail::descriptor_signature(sig + 6, da);
    if (job == 'V')
        detail::descriptor_signature(sig + 13, dz);
    detail::agree_signature(h, "pheevd_one_stage", sig);
    if (target && !p.n) return p;
    if (stored_only)
        detail::pheevd_uplo_check_alias<T>(h, job, n, nev, a, da, eval, z, dz);
    const detail::RowShare row_share(n,h->nprocs);
    const int ldy = std::max(1, row_share.count(h->myid));
    if (target) {
        detail::agree_local(h, "pheevd_target geometry", [&] {
            p.selected_plan = selected::geometry<R>(h->comm, n, nev, h->myid, h->nprocs, ldy);
            p.selected_plan.selection = job == 'V' ? selected::Selection::target_vectors
                                                   : selected::Selection::target_values;
            p.selected_plan.target = *target;
        });
    } else {
        p.selected_plan = selected_rows_policy<R>(h, job, n, nev, ldy);
    }
    if (!n)
        return p;
    if (job == 'V' && !stored_only) {
        const bool use_triangle = backend == DdlaBackend::CPU &&
            dz[DDLA_NB_] == da[DDLA_NB_] && dz[DDLA_CSRC_] == 0 &&
            detail::pheevd_cpu_triangle_shape<T>(job,uplo,n,nev,da[DDLA_MB_],p.pr,p.pc,h->major) &&
            detail::pheevd_hygon_triangle_workers(h->nprocs,h->node_ranks,h->host_threads,
                                                  detail::ScopedBlasThreads::current());
        // Preserve the ordinary entry's overlapping A/Z contract for either
        // reduction. All ranks must agree before entering different collectives.
        int flags[] = {p.backup ? 1 : 0, use_triangle ? 0 : 1};
        MPI_CHECK(MPI_Allreduce(MPI_IN_PLACE, flags, 2, MPI_INT, MPI_MAX, h->comm));
        p.backup = flags[0] != 0;
        p.stored_only = flags[1] == 0;
        if constexpr (std::is_same_v<T,double>)
            p.fused_upper_av = p.stored_only && uplo=='U' && n<=6000 && da[DDLA_MB_]==64 &&
                               detail::upper_triangle_avx2_available();
    }
    if (!p.stored_only)
        p.complete = pherm_complete_check(h, backend, uplo, n, a, da);
    if (job == 'V') {
        if (!p.selected_plan.n) p.vectors = pstedc_policy<R>(h, n, da[DDLA_MB_]);
        p.vectors.ldy = ldy;
        // The driver owns a separate, tightly packed row slab, disjoint from d/e/w.
        p.vectors.borrow_q2 = row_share.count(h->myid)>0;
        borrow_device_merge_work(p.vectors, p.output_scratch);

    } else if (!target)
        p.values = pstedc_values_policy<R>(h, n, da[DDLA_MB_]);
    return p;
}

template <class T>
OneStagePlan one_stage_check(const DdlaHandle_t& h, DdlaBackend backend, char job, char uplo, int n,
                             const T* a, const int* da, const typename real_type<T>::type* eval,
                             const T* z, const int* dz, int nev) {
    return one_stage_check<T>(h, backend, job, uplo, n, a, da, eval, z, dz, nev, false);
}

template <class T>
void one_stage_workspace_size(const DdlaHandle_t& h, const OneStagePlan& p, std::size_t* backend_bytes,
                              std::size_t* host_bytes) {
    using R = typename real_type<T>::type;
    if (p.backend == DdlaBackend::GPU && p.communication != ddlaGetCommunication(h))
        throw std::invalid_argument("pheevd_one_stage: communication changed; check and query a new plan");
    *backend_bytes = *host_bytes = 0;
    if (!p.n)
        return;
    std::size_t phase = 0, phase_host = 0, bytes = 0, host = 0;
    const auto stage = [&](std::size_t backend, std::size_t host) {
        phase = std::max(phase, backend);
        phase_host = std::max(phase_host, host);
    };
    phetrd_workspace_size<T>(h, p, &bytes, &host);
    stage(bytes, host);
    if (!p.stored_only) {
        const std::size_t capacity =
            p.backend == DdlaBackend::GPU ? p.output_scratch / (sizeof(T) / sizeof(R)) : 0;
        pherm_complete_workspace_size<T>(h, p.complete, capacity, &bytes, &host);
        stage(bytes, host);
    }
    if (p.job == 'V') {
        const std::size_t y =
            std::is_same<T, R>::value
                ? 0
                : detail::padded_bytes<R>(static_cast<std::size_t>(p.tridiagonal_vectors[DDLA_LLD_]) *
                                          num_loc(p.nev, p.z[DDLA_NB_], p.mc, p.z[DDLA_CSRC_], p.pc));
        const std::size_t rows=detail::padded_bytes<R>(std::size_t(p.vectors.ldy)*(p.selected_plan.n?p.nev:p.n));
        tridiagonal_rows_workspace_size<R>(h,p.selected_plan,p.vectors,&bytes,&host);
        stage(rows + bytes, host);
        matrix_impl::scatter_rows_workspace_size<R>(h,p.n,false,&bytes,&host,p.nev);
        const std::size_t redistribution = rows + y + bytes;
        const auto apply=punmtr_trd_geometry(h,p.backend,'L',p.reflector_uplo(),'N',p.n,p.nev,p.a.data(),p.z.data());
        punmtr_trd_workspace_size<T>(h,apply,&bytes);
        std::size_t late = std::max(redistribution, bytes);
        // The alias tile starts on a padded boundary. Scatter's final send
        // buffer can end between boundaries, even for an exact-size query.
        if (p.saved_elements)
            late = detail::padded_bytes<char>(late) + detail::padded_bytes<T>(p.saved_elements);
        stage(late, host);
    } else {
        if (p.selected_plan.n)
            tridiagonal_rows_workspace_size<R>(h, p.selected_plan, p.vectors, &bytes, &host);
        else
            pstedc_workspace_size<R>(h, p.values, &bytes, &host);
        stage(bytes, host);
    }
    *backend_bytes = detail::padded_bytes<T>(std::max(1, p.n - 1)) + phase;
    *host_bytes = detail::padded_bytes<R>(2 * static_cast<std::size_t>(p.n)) + phase_host;
}

template <DdlaBackend B, class T>
void one_stage_run(const DdlaHandle_t& h, const OneStagePlan& p, OneStageResources& resources, T* a,
                   typename real_type<T>::type* eval, T* z, int& info, detail::OneStageTimes* times,
                   void* backend_work, std::size_t backend_bytes, void* host_work, std::size_t host_bytes) {
    if constexpr (B == DdlaBackend::GPU)
        detail::agree_check(h, "pheevd_one_stage transport", [&](detail::Agree&) {
            if (p.communication != ddlaGetCommunication(h))
                throw std::invalid_argument("pheevd_one_stage: communication changed; check and query a new plan");
        });
    try {
        using R = typename real_type<T>::type;
        info = 0;
        if (times)
            *times = {};
        if (!p.n)
            return;
        const int n = p.n;
        const int* da = p.a.data();
        const int* dz = p.z.data();
        // Only tau and d | e live across the entire solve.
        char* const base = static_cast<char*>(backend_work);
        char* w = base;
        char* const host_base = static_cast<char*>(host_work);
        char* hw = host_base;
        T* const tau = detail::take<T>(w, std::max(1, n - 1));
        R* const de = detail::take<R>(hw, std::size_t(2) * n);
        assert(static_cast<std::size_t>(w - base) <= backend_bytes &&
               static_cast<std::size_t>(hw - host_base) <= host_bytes);
        void* const phase = w;
        const std::size_t phase_bytes = backend_bytes - static_cast<std::size_t>(w - base);
        void* const phase_host = hw;
        const std::size_t phase_host_bytes = host_bytes - static_cast<std::size_t>(hw - host_base);
        double last = 0;
        auto mark = [&](double* value) {
            if (times) {
                DDLA_CHECK(ddlaSynchronize(h));
                const double now = MPI_Wtime();
                if (value)
                    *value = now - last;
                last = now;
            }
        };
        mark(nullptr);
        if (!p.stored_only) {
            const auto capacity = B == DdlaBackend::GPU ? p.output_scratch / (sizeof(T) / sizeof(R)) : 0;
            pherm_complete_run<B, T>(h, p.complete, a, capacity ? z : nullptr, capacity, phase, phase_bytes,
                                     phase_host, phase_host_bytes);
        }
        mark(times ? &times->prepare : nullptr);

        phetrd_run<B,T>(h,p,resources,a,tau,de,info,phase,phase_bytes,phase_host,phase_host_bytes);
        mark(times ? &times->reduction : nullptr);
        if (p.job == 'N') {
            if (p.selected_plan.n)
                tridiagonal_rows_run<B,R>(h, p.selected_plan, p.vectors, nullptr, de, de+n,
                    eval, nullptr, nullptr, phase, phase_bytes, phase_host, phase_host_bytes);
            else
                pstedc_run<B, R>(h, p.values, de, de + n, eval, nullptr, phase, phase_bytes,
                                 phase_host, phase_host_bytes);
            mark(times ? &times->solve : nullptr);
            return;
        }
        // Keep the row slab until the existing bounded transfer has read it.
        // Real panels are communicated before any local complex widening.
        char* solve = static_cast<char*>(phase);
        R* const rows=detail::take<R>(solve,std::size_t(p.vectors.ldy)*(p.selected_plan.n?p.nev:n));
        const std::size_t solve_bytes=phase_bytes-std::size_t(solve-static_cast<char*>(phase));
        tridiagonal_rows_run<B,R>(h,p.selected_plan,p.vectors,
            resources.vectors?&*resources.vectors:nullptr,de,de+n,eval,rows,reinterpret_cast<R*>(z),
            solve,solve_bytes,phase_host,phase_host_bytes);
        mark(times ? &times->solve : nullptr);
        const int zr = num_loc(n, dz[DDLA_MB_], p.mr, dz[DDLA_RSRC_], p.pr);
        const int zc = num_loc(p.nev, dz[DDLA_NB_], p.mc, dz[DDLA_CSRC_], p.pc);
        // The row solve has finished with its scratch. Only now do overlapping
        // ranks need to keep a separate reflector or output tile.
        const std::size_t saved_bytes = detail::padded_bytes<T>(p.saved_elements);
        const std::size_t alignment = detail::padded_bytes<T>(1);
        const std::size_t aligned_phase = phase_bytes - phase_bytes % alignment;
        assert(saved_bytes <= aligned_phase);
        const std::size_t shared_bytes = saved_bytes ? aligned_phase - saved_bytes : phase_bytes;
        T* const saved = saved_bytes ? reinterpret_cast<T*>(w + shared_bytes) : nullptr;
        T* const output = p.redirect_output ? saved : z;
        const int* output_desc = p.redirect_output ? p.saved.data() : dz;
        const bool save_reflectors = saved && !p.redirect_output;
        const T* reflectors = save_reflectors ? saved : a;
        const int* reflector_desc = save_reflectors ? p.saved.data() : da;
        if (p.backup) {
            detail::agree_local(h, "pheevd_one_stage reflector copy", [&] {
                if (save_reflectors) {
                    const int ac = num_loc(n, da[DDLA_NB_], p.mc, 0, p.pc);
                    DDLA_CHECK(ddlaMemcpy2D(h, saved, std::size_t(p.saved[DDLA_LLD_]) * sizeof(T),
                                            a, std::size_t(da[DDLA_LLD_]) * sizeof(T),
                                            std::size_t(zr) * sizeof(T), ac));
                    DDLA_CHECK(ddlaSynchronize(h));
                }
            });
        }
        const int ldq = p.tridiagonal_vectors[DDLA_LLD_];
        R* y = nullptr;
        if constexpr (std::is_same<T, R>::value)
            y = output;
        else
            y = detail::take<R>(solve, static_cast<std::size_t>(ldq) * zc);
        matrix_impl::scatter_rows_run<B,R>(h,n,rows,p.vectors.ldy,false,n,p.nev,y,
            p.tridiagonal_vectors.data(),solve,
            shared_bytes-std::size_t(solve-static_cast<char*>(phase)),phase_host,phase_host_bytes,
            p.nev);
        if constexpr (!std::is_same<T, R>::value) {
            matrix_impl::convert_rows<B,T>(h, y, ldq, output, output_desc[DDLA_LLD_], zr, zc, false);
            // The next stage reuses the real input storage.
            DDLA_CHECK(ddlaSynchronize(h));
        }
        mark(times ? &times->redistribution : nullptr);
        const auto apply=punmtr_trd_geometry(h,B,'L',p.reflector_uplo(),'N',n,p.nev,reflector_desc,output_desc);
        punmtr_trd_run<B,T>(h,apply,reflectors,tau,output,phase,shared_bytes);
        if (p.redirect_output)
            DDLA_CHECK(ddlaMemcpy2D(h, z, std::size_t(dz[DDLA_LLD_]) * sizeof(T),
                                    saved, std::size_t(output_desc[DDLA_LLD_]) * sizeof(T),
                                    std::size_t(zr) * sizeof(T), zc));
        mark(times ? &times->backtransform : nullptr);
        DDLA_CHECK(ddlaSynchronize(h));
    } catch (...) {
        // Retire queued host reads before the caller reuses or releases scratch.
        if (ddlaGetBackend(h) == DdlaBackend::GPU)
            try {
                (void)ddlaSynchronize(h);
            } catch (...) {
            }
        throw;
    }
}

#define INST_ONE_STAGE_CHECK(T)                                                                              \
    template OneStagePlan one_stage_check<T>(const DdlaHandle_t&, DdlaBackend, char, char, int,              \
                                             const T*, const int*, const typename real_type<T>::type*,       \
                                             const T*, const int*, int);                                     \
    template OneStagePlan one_stage_check<T>(const DdlaHandle_t&, DdlaBackend, char, char, int,              \
                                             const T*, const int*, const typename real_type<T>::type*,       \
                                             const T*, const int*, int, bool, std::optional<double>);        \
    template void one_stage_workspace_size<T>(const DdlaHandle_t&, const OneStagePlan&, std::size_t*,        \
                                              std::size_t*)
DDLA_FOR_EACH_TYPE(INST_ONE_STAGE_CHECK)
#undef INST_ONE_STAGE_CHECK
} // namespace spectral_impl

template <DdlaBackend B, class T>
void pheevd_one_stage(const DdlaHandle_t& h, char job, char uplo, int n, int nev, T* a, const int* da,
                      typename real_type<T>::type* eval, T* z, const int* dz, int& info) {
    detail::pheevd_one_stage_timed<B, T>(h, job, uplo, n, a, da, eval, z, dz, info, nullptr,
                                       nev);
}

template <DdlaBackend B, class T>
void pheevd_one_stage_uplo(const DdlaHandle_t& h, char job, char uplo, int n, int nev,
                           T* a, const int* da, typename real_type<T>::type* eval,
                           T* z, const int* dz, int& info) {
    detail::one_stage_driver<B,T>(h, job, uplo, n, a, da, eval, z, dz, info, nullptr, nev, true);
}

template <DdlaBackend B, class T>
void pheevd_target(const DdlaHandle_t& h, char job, char uplo, int n, int nev,
                   typename real_type<T>::type target, T* a, const int* da,
                   typename real_type<T>::type* eval, T* z, const int* dz, int& info) {
    detail::one_stage_driver<B,T>(h, job, uplo, n, a, da, eval, z, dz, info, nullptr, nev, false, target);
}

#define INST_NEV(B,T) \
    template void pheevd_target<B,T>(const DdlaHandle_t&,char,char,int,int, \
        typename real_type<T>::type,T*,const int*,typename real_type<T>::type*,T*,const int*,int&); \
    template void pheevd_one_stage<B,T>(const DdlaHandle_t&,char,char,int,int, \
        T*,const int*,typename real_type<T>::type*,T*,const int*,int&); \
    template void pheevd_one_stage_uplo<B,T>(const DdlaHandle_t&,char,char,int,int, \
        T*,const int*,typename real_type<T>::type*,T*,const int*,int&)
DDLA_FOR_EACH_BACKEND_TYPE(INST_NEV)
#undef INST_NEV

#define INST(B, T)                                                                                           \
    template void spectral_impl::one_stage_run<B, T>(                                                        \
        const DdlaHandle_t&, const spectral_impl::OneStagePlan&, spectral_impl::OneStageResources&, T*,      \
        typename real_type<T>::type*, T*, int&, detail::OneStageTimes*, void*, std::size_t, void*,           \
        std::size_t);                                                                                        \
    template void detail::pheevd_one_stage_timed<B, T>(const DdlaHandle_t&, char, char, int, T*, const int*, \
                                                       typename real_type<T>::type*, T*, const int*, int&,   \
                                                       detail::OneStageTimes*, int)
DDLA_FOR_EACH_BACKEND_TYPE(INST)
#undef INST
} // namespace ddla
