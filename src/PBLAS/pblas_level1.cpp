#include "pblas_level1_impl.h"
#include <climits>

namespace ddla::level1_impl
{
namespace
{
void descriptor_capacity(const DdlaHandle_t& h, const int* d)
{
    if (!d || d[DDLA_DTYPE_] != DDLA_BLOCK_CYCLIC_2D || d[DDLA_M_] < 0 || d[DDLA_N_] < 0 ||
        d[DDLA_MB_] <= 0 || d[DDLA_NB_] <= 0 || h->nprows_ < 1 || h->npcols_ < 1 ||
        d[DDLA_RSRC_] < 0 || d[DDLA_RSRC_] >= h->nprows_ || d[DDLA_CSRC_] < 0 ||
        d[DDLA_CSRC_] >= h->npcols_)
        return;
    auto axis = [](int length, int block, int source, int p) {
        return static_cast<long long>(block) * p <= INT_MAX &&
               static_cast<long long>(std::max(0, length - 1)) / block + source <= INT_MAX &&
               2LL * p - 1 - source <= INT_MAX;
    };
    if (!axis(d[DDLA_M_], d[DDLA_MB_], d[DDLA_RSRC_], h->nprows_) ||
        !axis(d[DDLA_N_], d[DDLA_NB_], d[DDLA_CSRC_], h->npcols_))
        throw std::overflow_error("PBLAS Level1: descriptor indexing exceeds int capacity");
}
} // namespace
View geometry(const DdlaHandle_t& h, int n, int ix, int jx, const int* d, int inc)
{
    descriptor_capacity(h, d);
    check_desc(d, h);
    View v;
    v.row = inc == d[DDLA_M_];
    if (!v.row && inc != 1)
        throw std::invalid_argument("PBLAS Level1: increment must select a matrix row or column");
    if (ix < 1 || jx < 1 || ix - 1 > d[DDLA_M_] || jx - 1 > d[DDLA_N_])
        throw std::invalid_argument("PBLAS Level1: origin exceeds descriptor");
    if (n && (v.row ? (ix > d[DDLA_M_] || static_cast<long long>(jx - 1) + n > d[DDLA_N_])
                    : (jx > d[DDLA_N_] || static_cast<long long>(ix - 1) + n > d[DDLA_M_])))
        throw std::invalid_argument("PBLAS Level1: vector exceeds descriptor");
    v.start = (v.row ? jx : ix) - 1;
    v.fixed = (v.row ? ix : jx) - 1;
    v.block = d[v.row ? DDLA_NB_ : DDLA_MB_];
    v.source = d[v.row ? DDLA_CSRC_ : DDLA_RSRC_];
    v.processes = v.row ? h->npcols_ : h->nprows_;
    v.coordinate = v.row ? h->mypcol_ : h->myprow_;
    v.stride = v.row ? d[DDLA_LLD_] : 1;
    if (!n)
        return v;
    const int fixed_block = d[v.row ? DDLA_MB_ : DDLA_NB_],
              fixed_source = d[v.row ? DDLA_RSRC_ : DDLA_CSRC_];
    const int fixed_processes = v.row ? h->nprows_ : h->npcols_,
              fixed_me = v.row ? h->myprow_ : h->mypcol_;
    v.fixed_owner = indxg2p(v.fixed, fixed_block, fixed_source, fixed_processes);
    v.first = num_loc(v.start, v.block, v.coordinate, v.source, v.processes);
    if (v.fixed_owner == fixed_me) {
        v.count = num_loc(v.start + n, v.block, v.coordinate, v.source, v.processes) - v.first;
        const int fixed_local = indxg2l(v.fixed, fixed_block, fixed_processes);
        v.offset = v.row ? std::size_t(fixed_local) + std::size_t(v.first) * d[DDLA_LLD_]
                         : std::size_t(v.first) + std::size_t(fixed_local) * d[DDLA_LLD_];
    }
    return v;
}
int owner(const DdlaHandle_t& h, const View& v, int t)
{
    const int axis = indxg2p(v.start + t, v.block, v.source, v.processes);
    return v.row ? h->rc_to_rank(v.fixed_owner, axis) : h->rc_to_rank(axis, v.fixed_owner);
}
int global_index(const View& v, int local)
{
    return indxl2g(v.first + local, v.block, v.coordinate, v.source, v.processes) + 1;
}
Schedule schedule(const DdlaHandle_t& h, int n, const View& x, const View& y)
{
    Schedule s;
    s.send_count.assign(h->nprocs, 0);
    s.recv_count.assign(h->nprocs, 0);
    s.send_offset.resize(h->nprocs);
    s.recv_offset.resize(h->nprocs);
    auto each = [&](auto visit) {
        for (int t = 0; t < n;) {
            const int length = std::min(
                {n - t, x.block - (x.start + t) % x.block, y.block - (y.start + t) % y.block});
            visit(t, length, owner(h, x, t), owner(h, y, t));
            t += length;
        }
    };
    std::size_t sends = 0, receives = 0;
    each([&](int, int length, int from, int to) {
        if (from == h->myid) {
            s.send_count[to] += length;
            ++sends;
        }
        if (to == h->myid) {
            s.recv_count[from] += length;
            ++receives;
        }
    });
    for (int p = 0; p < h->nprocs; ++p) {
        s.send_offset[p] = s.send_total;
        s.recv_offset[p] = s.recv_total;
        s.send_total += s.send_count[p];
        s.recv_total += s.recv_count[p];
    }
    if (s.send_total != x.count || s.recv_total != y.count)
        throw std::logic_error("Level1 redistribution ownership mismatch");
    s.sends.reserve(sends);
    s.receives.reserve(receives);
    auto sc = s.send_offset, rc = s.recv_offset;
    each([&](int t, int length, int from, int to) {
        if (from == h->myid) {
            s.sends.push_back(
                {length, indxg2l(x.start + t, x.block, x.processes) - x.first, sc[to]});
            sc[to] += length;
        }
        if (to == h->myid) {
            s.receives.push_back(
                {length, indxg2l(y.start + t, y.block, y.processes) - y.first, rc[from]});
            rc[from] += length;
        }
    });
    return s;
}
bool colocated(const DdlaHandle_t& h, int n, const View& x, const View& y)
{
    for (int t = 0; t < n;) {
        if (owner(h, x, t) != owner(h, y, t))
            return false;
        t +=
            std::min({n - t, x.block - (x.start + t) % x.block, y.block - (y.start + t) % y.block});
    }
    return true;
}
} // namespace ddla::level1_impl
