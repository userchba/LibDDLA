#ifndef DDLA_PBLAS_LEVEL1_IMPL_H
#define DDLA_PBLAS_LEVEL1_IMPL_H

#include <ddla/ddla.h>
#include <ddla/ddla_vector.h>
#include "backend_api.h"
#include "BLAS/blas_impl.h"
#include "blas_pointer_mode.h"
#include "check_agree.h"
#include "comm_traits.h"
#include "ddla_desc.h"
#include "ddla_stream.h"
#include "helpers.h"
#include "mpi_datatype.h"
#include "require_backend.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace ddla::level1_impl
{

enum Operation {
    Amax = 1,
    Amin,
    Asum,
    Nrm2,
    Dot,
    Dotu,
    Dotc,
    Copy,
    Axpy,
    Scal,
    Swap,
    Rot,
    Rotm,
    Rotg,
    Rotmg
};
struct View {
    bool row = false;
    int start = 0, fixed = 0, block = 1, source = 0, processes = 1, coordinate = 0;
    int fixed_owner = 0, first = 0, count = 0, stride = 1;
    std::size_t offset = 0;
};
struct Segment {
    int count, local, packed;
};
struct Schedule {
    std::vector<int> send_count, recv_count, send_offset, recv_offset;
    std::vector<Segment> sends, receives;
    int send_total = 0, recv_total = 0;
};

View geometry(const DdlaHandle_t&, int, int, int, const int*, int);
int owner(const DdlaHandle_t&, const View&, int);
Schedule schedule(const DdlaHandle_t&, int, const View&, const View&);
int global_index(const View&, int);
bool colocated(const DdlaHandle_t&, int, const View&, const View&);

template <class T> constexpr int scalar_id()
{
    if constexpr (std::is_same_v<T, float>)
        return 0;
    else if constexpr (std::is_same_v<T, double>)
        return 1;
    else if constexpr (std::is_same_v<T, std::complex<float>>)
        return 2;
    else if constexpr (std::is_same_v<T, std::complex<double>>)
        return 3;
    else {
        static_assert(std::is_same_v<T, int>);
        return 4;
    }
}

template <class T> const T* data(const T* x, const View& v)
{
    return v.count ? x + v.offset : x;
}
template <class T> T* data(T* x, const View& v)
{
    return v.count ? x + v.offset : x;
}

// One row/column view is a positive-stride sequence. A span filter is cheap,
// but its padding must not make distinct rows in one parent appear aliased.
template <class T> bool overlaps(const T* x, const View& a, const T* y, const View& b)
{
    if (!a.count || !b.count)
        return false;
    x = data(x, a);
    y = data(y, b);
    if (!detail::matrix_overlaps(x, a.stride, 1, a.count, y, b.stride, 1, b.count))
        return false;
    auto px = reinterpret_cast<std::uintptr_t>(x), py = reinterpret_cast<std::uintptr_t>(y);
    int i = 0, j = 0;
    while (i < a.count && j < b.count) {
        if (px <= py ? py - px < sizeof(T) : px - py < sizeof(T))
            return true;
        if (px < py) {
            ++i;
            px += std::size_t(a.stride) * sizeof(T);
        } else {
            ++j;
            py += std::size_t(b.stride) * sizeof(T);
        }
    }
    return false;
}

template <DdlaBackend B, class T>
std::array<View, 2> check(const DdlaHandle_t& h, Operation op, int n, const T* x, int ix, int jx,
                          const int* dx, int incx, const T* y = nullptr, int iy = 1, int jy = 1,
                          const int* dy = nullptr, int incy = 1, bool binary = false,
                          bool disjoint = false, int flags = 0)
{
    std::array<View, 2> p;
    detail::agree_check(h, "PBLAS Level1", [&](detail::Agree& a) {
        detail::require_backend<B>(h, "PBLAS Level1");
        a.mode("Level1 operation", int(op));
        a.mode("Level1 scalar", scalar_id<T>());
        a.mode("Level1 branch", flags);
        if (h->comm == MPI_COMM_NULL || h->nprocs < 1 || h->communication_group_depth)
            throw std::invalid_argument("PBLAS Level1: unconfigured handle or active group");
        if (n < 0)
            throw std::invalid_argument("PBLAS Level1: negative length");
        p[0] = geometry(h, n, ix, jx, dx, incx);
        if (p[0].count && !x)
            throw std::invalid_argument("PBLAS Level1: null local X");
        if (binary) {
            p[1] = geometry(h, n, iy, jy, dy, incy);
            if (p[1].count && !y)
                throw std::invalid_argument("PBLAS Level1: null local Y");
        }
        for (const auto& v : p)
            if (v.count) {
                const auto limit =
                    std::size_t(std::numeric_limits<std::ptrdiff_t>::max()) / sizeof(T);
                if (v.offset > limit || std::size_t(v.count - 1) * v.stride > limit - v.offset)
                    throw std::overflow_error("PBLAS Level1: local address range exceeds capacity");
            }
        if (binary && disjoint && overlaps(x, p[0], y, p[1]))
            throw std::invalid_argument("PBLAS Level1: selected outputs overlap");
    });
    int signature[27] = {int(B), int(op), scalar_id<T>(), n,    ix, jx, incx, iy,
                         jy,     incy,    binary ? 1 : 0, flags};
    detail::descriptor_signature(signature + 12, dx);
    if (binary)
        detail::descriptor_signature(signature + 19, dy);
    detail::agree_signature(h, "PBLAS Level1", signature);
    return p;
}

template <DdlaBackend B, class Fn> void local_blas(const DdlaHandle_t& h, Fn&& fn)
{
    if constexpr (B == DdlaBackend::GPU) {
#if DDLA_HAS_GPU
        detail::blas_host_pointer_mode_scope mode(static_cast<gpublasHandle_t>(h->blasH));
        fn();
#endif
    } else
        fn();
}

template <DdlaBackend B, class Fn> void run(const DdlaHandle_t& h, const char* name, Fn&& fn)
{
    try {
        detail::agree_local(h, name, [&] {
            fn();
            DDLA_CHECK(ddlaSynchronize(h));
        });
    } catch (...) {
        if constexpr (B == DdlaBackend::GPU)
            try {
                (void)ddlaSynchronize(h);
            } catch (...) {
            }
        throw;
    }
}

// Two packed local-sized messages and one destination-order local vector.
// All schedule/storage/cache allocations happen before run starts communication.
template <DdlaBackend B, class T> struct Exchange {
    View source, target;
    Schedule plan;
    vector<T> send, receive, aligned;
    Exchange(const DdlaHandle_t& h, int n, const View& x, const View& y)
        : source(x), target(y), send(h), receive(h), aligned(h)
    {
        detail::agree_local(h, "Level1 redistribution workspace", [&] {
            plan = schedule(h, n, x, y);
            send.resize(plan.send_total);
            receive.resize(plan.recv_total);
            aligned.resize(y.count);
            if constexpr (B == DdlaBackend::GPU)
                if (h->communication() == DdlaCommunication::HostStagedMPI)
                    h->host_buffers<T>(send.size(), receive.size());
        });
    }
    void execute(const DdlaHandle_t& h, const T* x, bool packed = false)
    {
        run<B>(h, "Level1 source snapshot", [&] {
            for (const auto& s : plan.sends)
                DDLA_CHECK(ddlaMemcpy2D(
                    h, send.data() + s.packed, sizeof(T),
                    x + (packed ? std::size_t(s.local)
                                : source.offset + std::size_t(s.local) * source.stride),
                    (packed ? 1 : std::size_t(source.stride)) * sizeof(T), sizeof(T), s.count));
        });
        try {
            commAlltoallv<B>(h, CommScope::Grid, h->nprocs, send.data(), plan.send_count.data(),
                             plan.send_offset.data(), receive.data(), plan.recv_count.data(),
                             plan.recv_offset.data());
            run<B>(h, "Level1 destination ordering", [&] {
                for (const auto& s : plan.receives)
                    DDLA_CHECK(ddlaMemcpy2D(h, aligned.data() + s.local, sizeof(T),
                                            receive.data() + s.packed, sizeof(T), sizeof(T),
                                            s.count));
            });
        } catch (...) {
            if constexpr (B == DdlaBackend::GPU)
                try {
                    (void)ddlaSynchronize(h);
                } catch (...) {
                }
            throw;
        }
    }
};

template <DdlaBackend B, class T>
void store(const DdlaHandle_t& h, const T* packed, T* x, const View& v)
{
    if (v.count)
        DDLA_CHECK(ddlaMemcpy2D(h, data(x, v), std::size_t(v.stride) * sizeof(T), packed, sizeof(T),
                                sizeof(T), v.count));
}

// Colocated logical positions need only a local BLAS call. Snapshot an
// aliased source before the update, retaining exact COPY/AXPY overlap semantics.
template <DdlaBackend B, class T, class Function>
void local_update(const DdlaHandle_t& h, const T* x, const View& vx, T* y, const View& vy,
                  Function&& update)
{
    const bool snapshot = overlaps(x, vx, y, vy);
    vector<T> saved(h);
    detail::agree_local(h, "Level1 local snapshot workspace", [&] {
        if (snapshot)
            saved.resize(vx.count);
    });
    run<B>(h, "Level1 local update", [&] {
        if (!vy.count)
            return;
        if (snapshot)
            DDLA_CHECK(ddlaMemcpy2D(h, saved.data(), sizeof(T), data(x, vx),
                                    std::size_t(vx.stride) * sizeof(T), sizeof(T), vx.count));
        local_blas<B>(h, [&] {
            update(snapshot ? saved.data() : data(x, vx), snapshot ? 1 : vx.stride, data(y, vy),
                   vy.stride, vy.count);
        });
    });
}

template <class T>
bool identical(const DdlaHandle_t& h, int n, const T* x, const View& a, const T* y, const View& b)
{
    bool same = true;
    for (int t = 0; t < n;) {
        const int length =
            std::min({n - t, a.block - (a.start + t) % a.block, b.block - (b.start + t) % b.block});
        const int ax = owner(h, a, t), by = owner(h, b, t);
        if (ax != by)
            same = false;
        else if (ax == h->myid) {
            const int ai = indxg2l(a.start + t, a.block, a.processes) - a.first;
            const int bi = indxg2l(b.start + t, b.block, b.processes) - b.first;
            if (data(x, a) + std::size_t(ai) * a.stride !=
                    data(y, b) + std::size_t(bi) * b.stride ||
                (length > 1 && a.stride != b.stride))
                same = false;
        }
        t += length;
    }
    int all = same;
    MPI_CHECK(MPI_Allreduce(MPI_IN_PLACE, &all, 1, MPI_INT, MPI_MIN, h->comm));
    return all != 0;
}

template <DdlaBackend B, class T>
void swap_run(const DdlaHandle_t& h, int n, T* x, const View& vx, T* y, const View& vy)
{
    Exchange<B, T> xy(h, n, vx, vy), yx(h, n, vy, vx);
    xy.execute(h, x);
    yx.execute(h, y);
    run<B>(h, "pswap local update", [&] {
        store<B>(h, yx.aligned.data(), x, vx);
        store<B>(h, xy.aligned.data(), y, vy);
    });
}

template <DdlaBackend B, class T, class R, class Local>
R scalar_reduction(const DdlaHandle_t& h, const View& v, const T* x, Local&& local)
{
    vector<R> result(h);
    detail::agree_local(h, "Level1 local reduction workspace", [&] { result.resize(1); });
    R value{};
    run<B>(h, "Level1 local reduction", [&] {
        if (v.count) {
            local_blas<B>(h, [&] { local(v.count, data(x, v), v.stride, result.data()); });
            DDLA_CHECK(ddlaMemcpy(h, &value, result.data(), sizeof(R)));
        }
    });
    return value;
}

template <Operation Op, DdlaBackend B, class T>
void distributed_dot(const DdlaHandle_t& h, int n, const T* x, int ix, int jx, const int* dx,
                     int incx, const T* y, int iy, int jy, const int* dy, int incy, T& result)
{
    const auto p = check<B, T>(h, Op, n, x, ix, jx, dx, incx, y, iy, jy, dy, incy, true);
    if (!n) {
        result = T(0);
        return;
    }
    const auto local_dot = [&](const T* aligned_x, int stride_x) {
        return scalar_reduction<B, T, T>(h, p[1], y,
            [&](int count, const T* local_y, int stride_y, T* out) {
                if constexpr (Op == Dotu)
                    dotu<B, T>(h, count, aligned_x, stride_x, local_y, stride_y, out);
                else
                    dotc<B, T>(h, count, aligned_x, stride_x, local_y, stride_y, out);
            });
    };

    T local;
    if (colocated(h, n, p[0], p[1])) {
        local = local_dot(data(x, p[0]), p[0].stride);
    } else {
        Exchange<B, T> aligned(h, n, p[0], p[1]);
        aligned.execute(h, x);
        local = local_dot(aligned.aligned.data(), 1);
    }
    T total{};
    MPI_CHECK(MPI_Allreduce(&local, &total, 1, detail::mpi_datatype<T>(), MPI_SUM, h->comm));
    result = total;
}

template <DdlaBackend B, class T>
void extreme(const DdlaHandle_t& h, bool maximum, int n, const T* x, int ix, int jx, const int* dx,
             int incx, T& value, int& index)
{
    const auto v = check<B, T>(h, maximum ? Amax : Amin, n, x, ix, jx, dx, incx)[0];
    if (!n) {
        value = T(0);
        index = 0;
        return;
    }
    std::vector<T> values;
    std::vector<int> indices;
    detail::agree_local(h, "Level1 extrema workspace", [&] {
        values.resize(h->nprocs);
        indices.resize(h->nprocs);
    });
    T candidate{};
    int at = 0;
    run<B>(h, "Level1 local extreme", [&] {
        if (v.count) {
            int local = 0;
            local_blas<B>(h, [&] {
                if (maximum)
                    iamax<B, T>(h, v.count, data(x, v), v.stride, local);
                else
                    iamin<B, T>(h, v.count, data(x, v), v.stride, local);
            });
            if (local < 1 || local > v.count)
                throw std::runtime_error("PBLAS Level1: invalid backend extremum index");
            at = global_index(v, local - 1);
            DDLA_CHECK(ddlaMemcpy(h, &candidate, data(x, v) + std::size_t(local - 1) * v.stride,
                                  sizeof(T)));
        }
    });
    MPI_CHECK(MPI_Allgather(&candidate, 1, detail::mpi_datatype<T>(), values.data(), 1,
                            detail::mpi_datatype<T>(), h->comm));
    MPI_CHECK(MPI_Allgather(&at, 1, MPI_INT, indices.data(), 1, MPI_INT, h->comm));
    using R = typename real_type<T>::type;
    R best = 0;
    index = 0;
    value = T(0);
    for (int p = 0; p < h->nprocs; ++p)
        if (indices[p]) {
            R metric;
            if constexpr (std::is_arithmetic_v<T>)
                metric = std::abs(values[p]);
            else
                metric = std::abs(values[p].real()) + std::abs(values[p].imag());
            if (!index || (maximum ? metric > best : metric < best) ||
                (metric == best && indices[p] < index)) {
                best = metric;
                index = indices[p];
                value = values[p];
            }
        }
}

} // namespace ddla::level1_impl
#endif
