#include <ddla/ddla.h>
#include <ddla/ddla_vector.h>
#include "check_agree.h"
#include "comm_traits.h"
#include "ddla_desc.h"
#include "ddla_stream.h"
#include "instantiate.h"
#include "require_backend.h"

#include <algorithm>
#include <array>
#include <climits>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace ddla {
namespace {

// One member contributes presence, shape, coordinates, rank order, and the
// seven global descriptor fields. CTXT and LLD have only local meaning here.
constexpr int record_size = 13;
using Record = std::array<int, record_size>;

// Size alone cannot distinguish double from complex<float> in a collective.
template <class T>
constexpr int scalar_id()
{
    static_assert(std::is_same_v<T, float> || std::is_same_v<T, double> ||
                  std::is_same_v<T, std::complex<float>> || std::is_same_v<T, std::complex<double>>,
                  "pgemr2d supports the four standard BLAS scalar types");
    if constexpr (std::is_same_v<T, float>) return 0;
    else if constexpr (std::is_same_v<T, double>) return 1;
    else if constexpr (std::is_same_v<T, std::complex<float>>) return 2;
    else return 3;
}

struct Grid {
    int rows = 0, columns = 0, myrow = -1, mycol = -1;
    int mb = 1, nb = 1, rsrc = 0, csrc = 0;
    std::vector<int> ranks; // row-major coordinate -> execution-communicator rank
};

// Only locally owned source/destination intersections are retained. A piece
// describes a pitched local rectangle and its compact, per-peer message slot.
struct Piece {
    int rows, columns;
    std::size_t local, packed;
};

void check_region(const int* d, int i, int j, int m, int n)
{
    if (i < 1 || j < 1 || i - 1 > d[DDLA_M_] || j - 1 > d[DDLA_N_] ||
        m > d[DDLA_M_] - (i - 1) || n > d[DDLA_N_] - (j - 1))
        throw std::invalid_argument("pgemr2d: submatrix outside descriptor");
}

// Descriptor helpers use int block cycles and owner sums. Reject unsupported
// valid layouts before check_desc reaches num_loc; ordinary invalid descriptors
// retain check_desc's normal argument errors.
void check_index_capacity(const DdlaHandle_t& member, const int* desc)
{
    if (!member || !desc || desc[DDLA_DTYPE_] != DDLA_BLOCK_CYCLIC_2D ||
        member->nprows_ <= 0 || member->npcols_ <= 0 ||
        desc[DDLA_M_] < 0 || desc[DDLA_N_] < 0 ||
        desc[DDLA_MB_] <= 0 || desc[DDLA_NB_] <= 0 ||
        desc[DDLA_RSRC_] < 0 || desc[DDLA_RSRC_] >= member->nprows_ ||
        desc[DDLA_CSRC_] < 0 || desc[DDLA_CSRC_] >= member->npcols_)
        return;
    const auto axis = [](int length, int block, int source, int processes) {
        return static_cast<long long>(block) * processes <= INT_MAX &&
            static_cast<long long>(std::max(0, length - 1)) / block + source <= INT_MAX;
    };
    if (!axis(desc[DDLA_M_], desc[DDLA_MB_], desc[DDLA_RSRC_], member->nprows_) ||
        !axis(desc[DDLA_N_], desc[DDLA_NB_], desc[DDLA_CSRC_], member->npcols_))
        throw std::overflow_error("pgemr2d: descriptor indexing exceeds int capacity");
}

template <DdlaBackend Backend>
Record member_record(const DdlaHandle_t& execution, const DdlaHandle_t& member,
                     const int* desc, int i, int j, int m, int n, const void* data)
{
    Record result{};
    if (!member) return result;
    detail::require_backend<Backend>(member, "pgemr2d grid");
    if (member->comm == MPI_COMM_NULL || member->nprows_ <= 0 || member->npcols_ <= 0 ||
        member->myprow_ < 0 || member->myprow_ >= member->nprows_ ||
        member->mypcol_ < 0 || member->mypcol_ >= member->npcols_ ||
        static_cast<long long>(member->nprows_) * member->npcols_ != member->nprocs)
        throw std::invalid_argument("pgemr2d: grid handle is not configured");
    if (member->communication_group_depth)
        throw std::invalid_argument("pgemr2d: grid handle has an active communication group");
    if constexpr (Backend == DdlaBackend::GPU) {
        if (member->local_device != execution->local_device)
            throw std::invalid_argument("pgemr2d: grid and execution handles use different devices");
    }
    check_index_capacity(member, desc);
    check_desc(desc, member);
    check_region(desc, i, j, m, n);
    const int rows = num_loc(i - 1 + m, desc[DDLA_MB_], member->myprow_,
                            desc[DDLA_RSRC_], member->nprows_) -
                     num_loc(i - 1, desc[DDLA_MB_], member->myprow_,
                            desc[DDLA_RSRC_], member->nprows_);
    const int columns = num_loc(j - 1 + n, desc[DDLA_NB_], member->mypcol_,
                               desc[DDLA_CSRC_], member->npcols_) -
                        num_loc(j - 1, desc[DDLA_NB_], member->mypcol_,
                               desc[DDLA_CSRC_], member->npcols_);
    if (rows && columns && !data)
        throw std::invalid_argument("pgemr2d: null locally owned matrix region");
    result[0] = 1;
    result[1] = member->nprows_;
    result[2] = member->npcols_;
    result[3] = member->myprow_;
    result[4] = member->mypcol_;
    result[5] = member->major;
    detail::descriptor_signature(result.data() + 6, desc);
    return result;
}

Grid grid_from_records(const std::vector<int>& records, int operand, int peers, int rank)
{
    const int stride = 2 * record_size;
    const int* reference = nullptr;
    for (int p = 0; p < peers; ++p) {
        const int* entry = records.data() + std::size_t(p) * stride + operand * record_size;
        if (entry[0]) { reference = entry; break; }
    }
    if (!reference)
        throw std::invalid_argument("pgemr2d: operand grid has no members in the execution communicator");
    Grid grid;
    grid.rows = reference[1];
    grid.columns = reference[2];
    if (static_cast<long long>(grid.rows) * grid.columns > peers)
        throw std::invalid_argument("pgemr2d: execution communicator does not contain the operand grid");
    grid.mb = reference[9];
    grid.nb = reference[10];
    grid.rsrc = reference[11];
    grid.csrc = reference[12];
    grid.ranks.assign(std::size_t(grid.rows) * grid.columns, -1);
    for (int p = 0; p < peers; ++p) {
        const int* entry = records.data() + std::size_t(p) * stride + operand * record_size;
        if (!entry[0]) continue;
        if (entry[1] != grid.rows || entry[2] != grid.columns || entry[5] != reference[5] ||
            !std::equal(entry + 6, entry + record_size, reference + 6))
            throw std::invalid_argument("pgemr2d: operand grid or descriptor differs between members");
        const auto coordinate = std::size_t(entry[3]) * grid.columns + entry[4];
        if (grid.ranks[coordinate] != -1)
            throw std::invalid_argument("pgemr2d: duplicate operand-grid coordinate");
        grid.ranks[coordinate] = p;
        if (p == rank) { grid.myrow = entry[3]; grid.mycol = entry[4]; }
    }
    if (std::find(grid.ranks.begin(), grid.ranks.end(), -1) != grid.ranks.end())
        throw std::invalid_argument("pgemr2d: operand grid has a member outside the execution communicator");
    return grid;
}

// Coordinate completeness alone cannot distinguish unrelated same-shaped
// subcommunicators. Translate the actual member group, locally and without
// entering any operand-grid collective, and compare every coordinate's peer.
void check_membership(const DdlaHandle_t& execution, const DdlaHandle_t& member,
                      const Grid& grid)
{
    if (!member) return;
    std::vector<int> local_ranks(member->nprocs), translated(member->nprocs);
    for (int p = 0; p < member->nprocs; ++p) local_ranks[p] = p;
    MPI_Group operand = MPI_GROUP_NULL, union_group = MPI_GROUP_NULL;
    try {
        MPI_CHECK(MPI_Comm_group(member->comm, &operand));
        MPI_CHECK(MPI_Comm_group(execution->comm, &union_group));
        MPI_CHECK(MPI_Group_translate_ranks(operand, member->nprocs, local_ranks.data(),
                                            union_group, translated.data()));
        for (int p = 0; p < member->nprocs; ++p) {
            int row = 0, column = 0;
            member->rank_to_rc(p, row, column);
            if (translated[p] == MPI_UNDEFINED ||
                grid.ranks[std::size_t(row) * grid.columns + column] != translated[p])
                throw std::invalid_argument("pgemr2d: operand communicator differs between members");
        }
        MPI_CHECK(MPI_Group_free(&operand));
        MPI_CHECK(MPI_Group_free(&union_group));
    } catch (...) {
        if (operand != MPI_GROUP_NULL) (void)MPI_Group_free(&operand);
        if (union_group != MPI_GROUP_NULL) (void)MPI_Group_free(&union_group);
        throw;
    }
}

// The next coordinate owned by this process, starting at a global index.
// Missing members return a sentinel. Block-index arithmetic is widened before
// jumping, since a final jump can go beyond the descriptor's last int index.
long long next_owned(long long global, int block, int source, int processes, int coordinate)
{
    if (coordinate < 0) return std::numeric_limits<long long>::max() / 4;
    const long long index = global / block;
    const int owner = int((index + source) % processes);
    const int distance = int((static_cast<long long>(coordinate) - owner + processes) % processes);
    return distance == 0 ? global : (index + distance) * block;
}

// Intersect both operands' block boundaries in global window order. Jump over
// rows/columns owned by neither of this rank's grid coordinates, so there is
// no replicated global rectangle list or per-element ownership table.
template <class Visit>
void intersections(const Grid& a, const Grid& b, int m, int n,
                   int ia, int ja, int ib, int jb, Visit visit)
{
    for (int i = 0; i < m;) {
        const auto next = std::min(next_owned(static_cast<long long>(ia) + i, a.mb, a.rsrc,
                                             a.rows, a.myrow) - ia,
                                   next_owned(static_cast<long long>(ib) + i, b.mb, b.rsrc,
                                              b.rows, b.myrow) - ib);
        if (next >= m) break;
        i = int(next);
        const int ar = ia + i, br = ib + i;
        const int rows = std::min({m - i, a.mb - ar % a.mb, b.mb - br % b.mb});
        const int apr = indxg2p(ar, a.mb, a.rsrc, a.rows);
        const int bpr = indxg2p(br, b.mb, b.rsrc, b.rows);
        const bool source_row = apr == a.myrow;
        const bool target_row = bpr == b.myrow;
        for (int j = 0; j < n;) {
            const auto absent = std::numeric_limits<long long>::max() / 4;
            const auto ac = source_row ? next_owned(static_cast<long long>(ja) + j, a.nb,
                a.csrc, a.columns, a.mycol) - ja : absent;
            const auto bc = target_row ? next_owned(static_cast<long long>(jb) + j, b.nb,
                b.csrc, b.columns, b.mycol) - jb : absent;
            const auto next_column = std::min(ac, bc);
            if (next_column >= n) break;
            j = int(next_column);
            const int aj = ja + j, bj = jb + j;
            const int columns = std::min({n - j, a.nb - aj % a.nb, b.nb - bj % b.nb});
            const int apc = indxg2p(aj, a.nb, a.csrc, a.columns);
            const int bpc = indxg2p(bj, b.nb, b.csrc, b.columns);
            const int source = a.ranks[std::size_t(apr) * a.columns + apc];
            const int target = b.ranks[std::size_t(bpr) * b.columns + bpc];
            visit(ar, aj, br, bj, rows, columns, source, target);
            j += columns;
        }
        i += rows;
    }
}

int displacements(const std::vector<int>& counts, std::vector<int>& offsets)
{
    int total = 0;
    for (std::size_t p = 0; p < counts.size(); ++p) {
        offsets[p] = total;
        if (counts[p] > INT_MAX - total)
            throw std::overflow_error("pgemr2d: local packed count exceeds MPI int capacity");
        total += counts[p];
    }
    return total;
}

} // namespace

template <DdlaBackend Backend, typename T>
void pgemr2d(const DdlaHandle_t& h, int m, int n,
             const T* a, int ia, int ja, const int* da,
             T* b, int ib, int jb, const int* db,
             const DdlaHandle_t& source_handle, const DdlaHandle_t& destination_handle)
{
    std::array<int, 2 * record_size> local{};
    detail::agree_check(h, "pgemr2d", [&](detail::Agree& agreement) {
        detail::require_backend<Backend>(h, "pgemr2d");
        if (h->comm == MPI_COMM_NULL || h->nprocs <= 0)
            throw std::invalid_argument("pgemr2d: execution handle is not configured");
        if (h->communication_group_depth)
            throw std::invalid_argument("pgemr2d: execution handle has an active communication group");
        if (m < 0 || n < 0 || ia < 1 || ja < 1 || ib < 1 || jb < 1)
            throw std::invalid_argument("pgemr2d: invalid dimensions or origins");
        agreement.mode("pgemr2d transport", int(h->communication()));
        const auto source = member_record<Backend>(h, source_handle, da, ia, ja, m, n, a);
        const auto destination = member_record<Backend>(h, destination_handle, db, ib, jb, m, n, b);
        std::copy(source.begin(), source.end(), local.begin());
        std::copy(destination.begin(), destination.end(), local.begin() + record_size);
    });
    const int signature[] = {int(Backend), scalar_id<T>(), m, n, ia, ja, ib, jb};
    detail::agree_signature(h, "pgemr2d", signature);
    std::vector<int> records;
    detail::agree_local(h, "pgemr2d grid metadata", [&] {
        records.resize(std::size_t(h->nprocs) * local.size());
    });
    MPI_CHECK(MPI_Allgather(local.data(), int(local.size()), MPI_INT, records.data(),
                            int(local.size()), MPI_INT, h->comm));
    Grid source, destination;
    detail::agree_local(h, "pgemr2d grid maps", [&] {
        source = grid_from_records(records, 0, h->nprocs, h->myid);
        destination = grid_from_records(records, 1, h->nprocs, h->myid);
        check_membership(h, source_handle, source);
        check_membership(h, destination_handle, destination);
    });
    if (!m || !n) return;

    std::vector<int> send_counts, receive_counts, send_offsets, receive_offsets;
    std::vector<Piece> sends, receives;
    vector<T> send(h), receive(h);
    detail::agree_local(h, "pgemr2d transfer workspace", [&] {
        send_counts.assign(h->nprocs, 0);
        receive_counts.assign(h->nprocs, 0);
        send_offsets.resize(h->nprocs);
        receive_offsets.resize(h->nprocs);
        std::size_t send_pieces = 0, receive_pieces = 0;
        intersections(source, destination, m, n, ia - 1, ja - 1, ib - 1, jb - 1,
            [&](int, int, int, int, int rows, int columns, int from, int to) {
                const auto count = std::size_t(rows) * columns;
                const auto append = [&](std::vector<int>& counts, int peer) {
                    if (count > std::size_t(INT_MAX - counts[peer]))
                        throw std::overflow_error("pgemr2d: peer message exceeds MPI int capacity");
                    counts[peer] += int(count);
                };
                if (from == h->myid) { append(send_counts, to); ++send_pieces; }
                if (to == h->myid) { append(receive_counts, from); ++receive_pieces; }
            });
        const int send_total = displacements(send_counts, send_offsets);
        const int receive_total = displacements(receive_counts, receive_offsets);
        sends.reserve(send_pieces);
        receives.reserve(receive_pieces);
        auto send_cursor = send_offsets;
        auto receive_cursor = receive_offsets;
        intersections(source, destination, m, n, ia - 1, ja - 1, ib - 1, jb - 1,
            [&](int ar, int ac, int br, int bc, int rows, int columns, int from, int to) {
                const int count = int(std::size_t(rows) * columns);
                if (from == h->myid) {
                    const auto offset = std::size_t(indxg2l(ar, source.mb, source.rows)) +
                        std::size_t(indxg2l(ac, source.nb, source.columns)) * da[DDLA_LLD_];
                    sends.push_back({rows, columns, offset, std::size_t(send_cursor[to])});
                    send_cursor[to] += count;
                }
                if (to == h->myid) {
                    const auto offset = std::size_t(indxg2l(br, destination.mb, destination.rows)) +
                        std::size_t(indxg2l(bc, destination.nb, destination.columns)) * db[DDLA_LLD_];
                    receives.push_back({rows, columns, offset, std::size_t(receive_cursor[from])});
                    receive_cursor[from] += count;
                }
            });
        // Each buffer holds only this rank's active source/destination entries.
        // With balanced descriptors this is O(m*n/P); metadata is O(P + local
        // ownership intersections), never a replicated global matrix/list.
        send.resize(send_total);
        receive.resize(receive_total);
        if constexpr (Backend == DdlaBackend::GPU) {
            if (h->communication() == DdlaCommunication::HostStagedMPI)
                h->host_buffers<T>(send.size(), receive.size());
        }
    });

    try {
        detail::agree_local(h, "pgemr2d source packing", [&] {
            if (source_handle && source_handle != h) DDLA_CHECK(ddlaSynchronize(source_handle));
            if (destination_handle && destination_handle != h && destination_handle != source_handle)
                DDLA_CHECK(ddlaSynchronize(destination_handle));
            for (const auto& piece : sends)
                DDLA_CHECK(ddlaMemcpy2D(h, send.data() + piece.packed,
                    std::size_t(piece.rows) * sizeof(T), a + piece.local,
                    std::size_t(da[DDLA_LLD_]) * sizeof(T), std::size_t(piece.rows) * sizeof(T),
                    piece.columns));
            // All local sources, including self-transfers, are snapshots before
            // any rank writes B. This also orders GPU packs before communication.
            DDLA_CHECK(ddlaSynchronize(h));
        });
        commAlltoallv<Backend>(h, CommScope::Grid, h->nprocs,
            send.data(), send_counts.data(), send_offsets.data(),
            receive.data(), receive_counts.data(), receive_offsets.data());
        detail::agree_local(h, "pgemr2d destination unpacking", [&] {
            for (const auto& piece : receives)
                DDLA_CHECK(ddlaMemcpy2D(h, b + piece.local,
                    std::size_t(db[DDLA_LLD_]) * sizeof(T), receive.data() + piece.packed,
                    std::size_t(piece.rows) * sizeof(T), std::size_t(piece.rows) * sizeof(T),
                    piece.columns));
            DDLA_CHECK(ddlaSynchronize(h));
        });
    } catch (...) {
        if constexpr (Backend == DdlaBackend::GPU)
            try { (void)ddlaSynchronize(h); } catch (...) {}
        throw;
    }
}

// Same-grid redistribution already has a tuned unit-copy/snapshot path in
// PGEADD. No arithmetic reads the unused second operand when beta is zero.
template <DdlaBackend Backend, typename T>
void pgemr2d(const DdlaHandle_t& h, int m, int n,
             const T* a, int ia, int ja, const int* da,
             T* b, int ib, int jb, const int* db)
{
    detail::agree_check(h, "pgemr2d descriptor indexing", [&](detail::Agree&) {
        detail::require_backend<Backend>(h, "pgemr2d");
        check_index_capacity(h, da);
        check_index_capacity(h, db);
    });
    const int signature[] = {int(Backend), scalar_id<T>()};
    detail::agree_signature(h, "pgemr2d scalar type", signature);
    pgeadd<Backend, T>(h, 'N', 'N', m, n, T(1), a, ia, ja, da,
        T(0), static_cast<const T*>(nullptr), ib, jb, db, b, ib, jb, db);
}

#define INSTANTIATE_GEMR2D(B, T) \
    template void pgemr2d<B, T>(const DdlaHandle_t&, int, int, const T*, int, int, const int*, T*, int, int, const int*); \
    template void pgemr2d<B, T>(const DdlaHandle_t&, int, int, const T*, int, int, const int*, T*, int, int, const int*, const DdlaHandle_t&, const DdlaHandle_t&)
DDLA_FOR_EACH_BACKEND_TYPE(INSTANTIATE_GEMR2D)
#undef INSTANTIATE_GEMR2D

} // namespace ddla
