#ifndef DDLA_MPI_BROADCAST_PLAN_H
#define DDLA_MPI_BROADCAST_PLAN_H

#include <mpi.h>
#include <cstddef>
#include <vector>

namespace ddla {

// Owned by the handle for one grid scope. Connections are collective only
// within that scope and are created on the first large device broadcast.
class MpiBroadcastPlan {
    struct Root { int slot; int lane_rank; };
    std::vector<Root> roots_;
    MPI_Comm node_ = MPI_COMM_NULL;
    MPI_Comm lane_ = MPI_COMM_NULL;
    int slot_ = 0;
    bool prepared_ = false;

public:
    static constexpr std::size_t minimum_bytes = 1024 * 1024;
    bool prepare(MPI_Comm group);
    void broadcast(void* buffer, int bytes, int root) const;
    void reset(bool mpi_finalized);
};

} // namespace ddla

#endif
