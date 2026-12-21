#ifndef DDLA_STREAM_H
#define DDLA_STREAM_H

#include <ddla/ddla_handle_t.h>
#include "communicator.h"
#include "mpi_broadcast_plan.h"
#include <mpi.h>
#include <array>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace ddla {

// One layout for every backend and communication mode. Only ddla_stream.cpp
// manages compute resources; communicator.cpp manages CCL resources. CPU
// handles leave every opaque slot null.
class DdlaStream {
public:
    // -- per-handle device selection (replaces static local_device) ---------
    int local_device = -1;
    // Ranks of this communicator in the same shared-memory domain, cached
    // by ddlaSet alongside the host budget. Used by collective method policy.
    int node_ranks = 0;

    // -- MPI communicators --------------------------------------------------
    MPI_Comm comm      = MPI_COMM_NULL;   // duplicated from user, owned
    MPI_Comm row_comm  = MPI_COMM_NULL;
    MPI_Comm col_comm  = MPI_COMM_NULL;
    int myid  = -1, nprocs = 0;
    int myprow_ = -1, nprows_ = 0, mypcol_ = -1, npcols_ = 0;
    std::array<MpiBroadcastPlan, 3> buffer_broadcast_plans;

    void* nccl_comm     = nullptr;
    void* nccl_row_comm = nullptr;
    void* nccl_col_comm = nullptr;

    void* stream = nullptr;
    void* stream_data = nullptr;
    // Private LEVEL queue of the eigensolver back-transform (Hb2stAccum), see level_queue().
    void* stream_level = nullptr;
    static constexpr int kBatchedSolverLanes = 4;
    void* batched_streams[kBatchedSolverLanes] = {};
    void* batched_solvers[kBatchedSolverLanes] = {};
    void* batched_blas[kBatchedSolverLanes] = {};
    ddlaEvent_t batched_start = nullptr;
    ddlaEvent_t batched_done[kBatchedSolverLanes] = {};
    // Prepared once with the GPU handle, never created inside borrowed GEMM.
    // Metadata fences retire host reads; ready/reuse fence device panel slots.
    ddlaEvent_t summa_ready[2] = {};
    ddlaEvent_t summa_reuse[2] = {};
    ddlaEvent_t summa_input = nullptr;
    ddlaEvent_t summa_metadata[2] = {};
    void* solverH = nullptr;
    void* blasH   = nullptr;

    // Pack small flags together before the aligned backend/strategy fields.
    // This object is private; the installed handle remains an opaque pointer.
    char major = 'R';
    bool initialized = false;
    bool batched_lanes_ready = false;
    bool destroyed   = false;
    bool hip_gfx906  = false;  // local kernels only
    bool all_hip_gfx906 = false;  // communicator-wide schedules
    static constexpr bool is_gfx906(std::string_view arch)
    {
        return arch.substr(0,arch.find(':')) == "gfx906";
    }

    // -- backend identity (set during ddlaInit) -----------------------------
    // Placeholder until ddlaInit overwrites it; never consulted before that.
    DdlaBackend backend = DdlaBackend::CPU;
    const Communicator* communicator = Communicator::get(DdlaBackend::CPU, DdlaCommunication::MPI);
    DdlaCommunication communication() const noexcept { return communicator->mode(); }
    // Internal groups may be rank-local. Transport changes are forbidden until
    // they close; a handle is never used concurrently by application threads.
    int communication_group_depth = 0;
    void* communication_group_queue = nullptr;

    // -- host threading ----------------------------------------------------
    // Host-loop and eigensolver budget, frozen collectively by ddlaSet for
    // this communicator, affinity and environment. Reconfigure the handle
    // to adopt changed bindings or overrides. Checked plans copy this value.
    int host_threads = 1;

    void* level_queue();
    void ensure_batched_solver_lanes();
    int getLocalDevice(MPI_Comm local_comm) const;
    void set_local_device(int dev);
    bool agree_device_binding(MPI_Comm group, bool failed);
    void init(MPI_Comm comm_group, char major);
    void init(int nprows, int npcols, MPI_Comm comm_group, char major);
    void clean();
    void select_communication(DdlaCommunication mode);
    ~DdlaStream();
    void check_memory();
    void rank_to_rc(int rank, int& row, int& col) const
    {
        if (major == 'R') { row = rank / npcols_; col = rank % npcols_; }
        else if (major == 'C') { row = rank % nprows_; col = rank / nprows_; }
        else throw std::runtime_error("major should be 'R' or 'C'\n");
    }
    int rc_to_rank(int row, int col) const
    {
        if (major == 'R') return row * npcols_ + col;
        if (major == 'C') return col * nprows_ + row;
        throw std::runtime_error("major should be 'R' or 'C'\n");
    }
};

// These topology/group operations need the completed handle layout.
inline MPI_Comm Communicator::mpi_comm(const DdlaHandle_t& h, CommScope scope) noexcept
{
    switch (scope) {
    case CommScope::Row: return h->row_comm;
    case CommScope::Col: return h->col_comm;
    default: return h->comm;
    }
}

inline void Communicator::group_start(const DdlaHandle_t& h, void* queue) const
{
    void* const selected = queue ? queue : h->stream;
    if (h->communication_group_depth && h->communication_group_queue != selected)
        throw std::runtime_error("ddla: a communication group must use one queue");
    if (!h->communication_group_depth) h->communication_group_queue = selected;
    ++h->communication_group_depth;
}

inline void Communicator::group_end(const DdlaHandle_t& h, void* queue) const
{
    if (h->communication_group_depth <= 0)
        throw std::runtime_error("ddla: communication group is not active");
    if (h->communication_group_queue != (queue ? queue : h->stream))
        throw std::runtime_error("ddla: a communication group must use one queue");
    if (!--h->communication_group_depth) h->communication_group_queue = nullptr;
}

} // namespace ddla

#endif // DDLA_STREAM_H
