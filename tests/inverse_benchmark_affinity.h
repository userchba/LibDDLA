#pragma once
#include "ddla_stream.h"
#include <array>
#include <atomic>
#include <cstdlib>
#include <ddla/ddla.h>
#include <dlfcn.h>
#include <iostream>
#include <sched.h>
#include <sstream>
#include <stdexcept>
#include <vector>
#if defined(_OPENMP)
#include <omp.h>
#endif
using namespace ddla;
#if defined(__linux__) && defined(_OPENMP)
namespace
{
constexpr int affinity_capacity = 1024;
struct BlasAffinityProbe
{
    std::array<cpu_set_t, affinity_capacity> masks{};
    std::array<int, affinity_capacity> teams{}, status{};
    std::array<bool, affinity_capacity> seen{};
    std::atomic<int> regions{0};
    std::atomic<bool> overflow{false};
};
std::atomic<BlasAffinityProbe *> armed_blas_probe{nullptr};
struct BlasProbeCall
{
    void (*function)(void *);
    void *data;
    BlasAffinityProbe *probe;
};
void record_blas_worker(void *opaque)
{
    auto &call = *static_cast<BlasProbeCall *>(opaque);
    const int index = omp_get_thread_num();
    if (index < affinity_capacity)
    {
        auto &p = *call.probe;
        CPU_ZERO(&p.masks[index]);
        p.status[index] = sched_getaffinity(0, sizeof(cpu_set_t), &p.masks[index]);
        p.teams[index] = omp_get_num_threads();
        p.seen[index] = true;
    }
    else
        call.probe->overflow.store(true, std::memory_order_relaxed);
    call.function(call.data);
}
} // namespace
// Observe the actual OpenBLAS OpenMP team only during the untimed warm-up.
// Numerical timing calls pass directly through the same unarmed wrapper in
// baseline and candidate processes.
extern "C" void GOMP_parallel(void (*function)(void *), void *data, unsigned threads,
                              unsigned flags)
{
    using Parallel = void (*)(void (*)(void *), void *, unsigned, unsigned);
    static auto real = reinterpret_cast<Parallel>(dlsym(RTLD_NEXT, "GOMP_parallel"));
    if (!real)
        std::abort();
    auto *probe = armed_blas_probe.load(std::memory_order_acquire);
    if (!probe || omp_in_parallel())
    {
        real(function, data, threads, flags);
        return;
    }
    probe->regions.fetch_add(1, std::memory_order_relaxed);
    BlasProbeCall call{function, data, probe};
    real(record_blas_worker, &call, threads, flags);
}
#endif

void verify_cpu_affinity(DdlaHandle_t h)
{
#if defined(__linux__)
    using Count = int (*)();
    using Affinity = int (*)(int, std::size_t, cpu_set_t *);
    auto count = reinterpret_cast<Count>(dlsym(RTLD_DEFAULT, "openblas_get_num_threads"));
    auto parallel = reinterpret_cast<Count>(dlsym(RTLD_DEFAULT, "openblas_get_parallel"));
    auto affinity = reinterpret_cast<Affinity>(dlsym(RTLD_DEFAULT, "openblas_getaffinity"));
    if (!count || !parallel)
        throw std::runtime_error("OpenBLAS provider/thread queries unavailable");
    const int provider = parallel(), threads = count();
    const int expected = std::getenv("OPENBLAS_NUM_THREADS")
                             ? std::atoi(std::getenv("OPENBLAS_NUM_THREADS"))
                             : threads;
    cpu_set_t rank_mask;
    CPU_ZERO(&rank_mask);
    if (sched_getaffinity(0, sizeof(rank_mask), &rank_mask))
        throw std::runtime_error("sched_getaffinity failed");
    bool ok = threads == expected && CPU_COUNT(&rank_mask) == expected;
    constexpr int dim = 2048;
    std::vector<double> a(std::size_t(dim) * dim, 1), b(a), c(a.size());
#if defined(_OPENMP)
    BlasAffinityProbe probe;
    if (provider == 2)
        armed_blas_probe.store(&probe, std::memory_order_release);
#endif
    try
    {
        ddla::gemm<double>(h, 'N', 'N', dim, dim, dim, 1., a.data(), dim, b.data(), dim, 0.,
                           c.data(), dim);
    }
    catch (...)
    {
#if defined(_OPENMP)
        armed_blas_probe.store(nullptr, std::memory_order_release);
#endif
        throw;
    }
#if defined(_OPENMP)
    armed_blas_probe.store(nullptr, std::memory_order_release);
#endif
    std::ostringstream message;
    message << "AFFINITY rank=" << h->myid << " blas_threads=" << threads << " provider="
            << (provider == 2   ? "openmp"
                : provider == 1 ? "pthreads"
                                : "unsupported")
            << " allowed_cpus=";
    for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu)
        if (CPU_ISSET(cpu, &rank_mask))
            message << cpu << ',';
    message << " worker_masks=";
    if (provider == 1 && affinity)
    {
        // OpenBLAS pthread builds index workers first and the caller last.
        for (int i = 0; i < threads; ++i)
        {
            cpu_set_t mask;
            CPU_ZERO(&mask);
            const int status = affinity(i, sizeof(mask), &mask);
            ok = ok && status == 0 && CPU_EQUAL(&mask, &rank_mask);
            message << i << ':' << CPU_COUNT(&mask) << ',';
        }
    }
    else if (provider == 2)
    {
#if defined(_OPENMP)
        ok = ok && probe.regions.load() > 0 && !probe.overflow.load() &&
             threads <= affinity_capacity;
        for (int i = 0; i < std::min(threads, affinity_capacity); ++i)
        {
            ok = ok && probe.seen[i] && probe.status[i] == 0 && probe.teams[i] == threads &&
                 CPU_EQUAL(&probe.masks[i], &rank_mask);
            message << i << ':' << (probe.seen[i] ? CPU_COUNT(&probe.masks[i]) : 0) << ',';
        }
        message << " regions=" << probe.regions.load();
#else
        ok = false;
        message << "unavailable-without-OpenMP";
#endif
    }
    else
        ok = false;
    cpu_set_t after;
    CPU_ZERO(&after);
    ok = ok && sched_getaffinity(0, sizeof(after), &after) == 0 && CPU_EQUAL(&after, &rank_mask) &&
         count() == threads;
    message << " pass=" << ok;
    for (int r = 0; r < h->nprows_ * h->npcols_; ++r)
    {
        MPI_Barrier(h->comm);
        if (r == h->myid)
            std::cout << message.str() << std::endl;
    }
    int bad = !ok;
    MPI_Allreduce(MPI_IN_PLACE, &bad, 1, MPI_INT, MPI_MAX, h->comm);
    if (bad)
        throw std::runtime_error("OpenBLAS actual math-worker affinity/thread-count mismatch");
#endif
}
