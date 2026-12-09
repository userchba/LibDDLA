#include "communicator.h"
#include "check_agree.h"
#include "ddla_connector.h"
#include "ddla_stream.h"
#include "mpi_communicator.h"

#include <algorithm>
#include <array>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace ddla {
namespace {

#if DDLA_HAS_GPU && defined(DDLA_USE_CCL)
bool create_comm(void*& opaque, MPI_Comm group)
{
    int rank = 0, size = 0;
    MPI_CHECK(MPI_Comm_rank(group, &rank));
    MPI_CHECK(MPI_Comm_size(group, &size));
    gpucclUniqueId id;
    int failed = rank == 0 && gpucclGetUniqueId(&id) != gpucclSuccess;
    MPI_CHECK(MPI_Bcast(&failed, 1, MPI_INT, 0, group));
    if (failed) return false;
    MPI_CHECK(MPI_Bcast(&id, sizeof(id), MPI_BYTE, 0, group));
    gpucclComm_t native = nullptr;
    failed = gpucclCommInitRank(&native, size, id, rank) != gpucclSuccess;
    MPI_CHECK(MPI_Allreduce(MPI_IN_PLACE, &failed, 1, MPI_INT, MPI_MAX, group));
    if (failed) {
        if (native) (void)gpucclCommAbort(native);
        return false;
    }
    opaque = native;
    return true;
}

bool release_comm(void*& opaque, bool abort = false)
{
    if (!opaque) return true;
    const auto native = static_cast<gpucclComm_t>(opaque);
    const auto status = abort ? gpucclCommAbort(native) : gpucclCommDestroy(native);
    opaque = nullptr;
    return status == gpucclSuccess;
}

class CclCommunicator final : public Communicator {
    static gpuStream_t work_queue(const DdlaHandle_t& h, void* queue)
    {
        void* const selected = queue ? queue : h->stream;
        if (h->communication_group_depth && h->communication_group_queue != selected)
            throw std::runtime_error("ddla: a communication group must use one queue");
        return static_cast<gpuStream_t>(selected);
    }
    static gpucclComm_t native(const DdlaHandle_t& h, CommScope scope)
    {
        switch (scope) {
        case CommScope::Row: return static_cast<gpucclComm_t>(h->nccl_row_comm);
        case CommScope::Col: return static_cast<gpucclComm_t>(h->nccl_col_comm);
        default: return static_cast<gpucclComm_t>(h->nccl_comm);
        }
    }
    static gpucclRedOp_t reduction(MPI_Op op)
    {
        if (op == MPI_SUM) return gpucclSum;
        if (op == MPI_PROD) return gpucclProd;
        if (op == MPI_MIN) return gpucclMin;
        if (op == MPI_MAX) return gpucclMax;
        return static_cast<gpucclRedOp_t>(-1);
    }
    static auto reduction_type(MPI_Datatype type, std::size_t& count)
    {
        if (type == MPI_FLOAT) return gpucclFloat32;
        if (type == MPI_DOUBLE) return gpucclFloat64;
        count *= 2;
        if (type == MPI_CXX_FLOAT_COMPLEX) return gpucclFloat32;
        return gpucclFloat64;
    }
public:
    DdlaCommunication mode() const noexcept override { return DdlaCommunication::CCL; }
    void initialize(const DdlaHandle_t& h) const override
    {
        if (h->nccl_comm) return;
        void* temporary[3] = {};
        MPI_Comm groups[] = {h->comm, h->row_comm, h->col_comm};
        for (int i = 0; i < 3; ++i) {
            int failed = !create_comm(temporary[i], groups[i]);
            MPI_CHECK(MPI_Allreduce(MPI_IN_PLACE, &failed, 1, MPI_INT, MPI_MAX, h->comm));
            if (failed) {
                for (auto& resource : temporary) (void)release_comm(resource, true);
                throw std::runtime_error("ddla: CCL communicator initialization failed");
            }
        }
        h->nccl_comm = temporary[0];
        h->nccl_row_comm = temporary[1];
        h->nccl_col_comm = temporary[2];
    }
    void release(const DdlaHandle_t& h, bool collective) const override
    {
        if (!h->nccl_comm && !h->nccl_row_comm && !h->nccl_col_comm) return;
        int failed = !release_comm(h->nccl_comm);
        failed = !release_comm(h->nccl_row_comm) || failed;
        failed = !release_comm(h->nccl_col_comm) || failed;
        if (collective) MPI_CHECK(MPI_Allreduce(MPI_IN_PLACE, &failed, 1, MPI_INT, MPI_MAX, h->comm));
        if (failed) throw std::runtime_error("ddla: CCL communicator cleanup failed");
    }
    void group_start(const DdlaHandle_t& h, void* queue) const override
    {
        Communicator::group_start(h, queue);
        try { CCL_CHECK(gpucclGroupStart()); }
        catch (...) { Communicator::group_end(h, queue); throw; }
    }
    void group_end(const DdlaHandle_t& h, void* queue) const override
    {
        Communicator::group_end(h, queue);
        CCL_CHECK(gpucclGroupEnd());
    }
    void bcast(const DdlaHandle_t& h, CommScope scope, void* buffer, std::size_t count,
               MPI_Datatype, std::size_t width, int root, void* queue) const override
    {
        CCL_CHECK(gpucclBcast(buffer, count * width, gpucclInt8, root,
                              native(h, scope), work_queue(h, queue)));
    }
    void send(const DdlaHandle_t& h, CommScope scope, const void* buffer, std::size_t count,
              MPI_Datatype, std::size_t width, int peer, void* queue) const override
    {
        CCL_CHECK(gpucclSend(buffer, count * width, gpucclInt8, peer,
                             native(h, scope), work_queue(h, queue)));
    }
    void recv(const DdlaHandle_t& h, CommScope scope, void* buffer, std::size_t count,
              MPI_Datatype, std::size_t width, int peer, void* queue) const override
    {
        CCL_CHECK(gpucclRecv(buffer, count * width, gpucclInt8, peer,
                             native(h, scope), work_queue(h, queue)));
    }
    void sendrecv(const DdlaHandle_t& h, CommScope scope,
                  const void* send, std::size_t send_count, int dest,
                  void* recv, std::size_t recv_count, int source,
                  MPI_Datatype type, std::size_t width, void* queue) const override
    {
        group_start(h, queue);
        try {
            if (send_count) this->send(h, scope, send, send_count, type, width, dest, queue);
            if (recv_count) this->recv(h, scope, recv, recv_count, type, width, source, queue);
        } catch (...) {
            try { group_end(h, queue); } catch (...) {}
            throw;
        }
        group_end(h, queue);
    }
    void allreduce(const DdlaHandle_t& h, CommScope scope, const void* send, void* recv,
                   int count, MPI_Datatype type, std::size_t, MPI_Op op, void* queue) const override
    {
        std::size_t components = count;
        const auto datatype = reduction_type(type, components);
        CCL_CHECK(gpucclAllReduce(send, recv, components, datatype, reduction(op),
                                  native(h, scope), work_queue(h, queue)));
    }
    void reduce_sum(const DdlaHandle_t& h, CommScope scope, const void* send, void* recv,
                    int count, MPI_Datatype type, std::size_t, int root, void* queue) const override
    {
        std::size_t components = count;
        const auto datatype = reduction_type(type, components);
        CCL_CHECK(gpucclReduce(send, recv, components, datatype, gpucclSum, root,
                               native(h, scope), work_queue(h, queue)));
    }
    void allgather(const DdlaHandle_t& h, CommScope scope, const void* send, void* recv,
                   std::size_t count, MPI_Datatype, std::size_t width, void* queue) const override
    {
        CCL_CHECK(gpucclAllGather(send, recv, count * width, gpucclInt8,
                                  native(h, scope), work_queue(h, queue)));
    }
    void alltoallv(const DdlaHandle_t& h, CommScope scope, int nprocs,
                   const void* send, const int* send_counts, const int* send_displs,
                   void* recv, const int* recv_counts, const int* recv_displs,
                   MPI_Datatype type, std::size_t width, void* queue) const override
    {
        group_start(h, queue);
        try {
            for (int p = 0; p < nprocs; ++p) {
                if (send_counts[p] > 0)
                    this->send(h, scope, static_cast<const std::byte*>(send) + std::size_t(send_displs[p]) * width,
                               send_counts[p], type, width, p, queue);
                if (recv_counts[p] > 0)
                    this->recv(h, scope, static_cast<std::byte*>(recv) + std::size_t(recv_displs[p]) * width,
                               recv_counts[p], type, width, p, queue);
            }
        } catch (...) {
            try { group_end(h, queue); } catch (...) {}
            throw;
        }
        group_end(h, queue);
    }
};
#endif

} // namespace

bool MpiBroadcastPlan::prepare(MPI_Comm group)
{
    if (prepared_) return lane_ != MPI_COMM_NULL;
    int size = 0;
    MPI_CHECK(MPI_Comm_size(group, &size));
    if (size < 4) {
        prepared_ = true;
        return false;
    }

    int rank = 0;
    MPI_CHECK(MPI_Comm_rank(group, &rank));
    int enabled = 1;
    if (rank == 0) {
        const char* mode = std::getenv("DDLA_MPI_BCAST");
        enabled = !mode || std::strcmp(mode, "flat") != 0;
    }
    MPI_CHECK(MPI_Bcast(&enabled, 1, MPI_INT, 0, group));
    if (!enabled) {
        prepared_ = true;
        return false;
    }

    MPI_CHECK(MPI_Comm_split_type(group, MPI_COMM_TYPE_SHARED, rank, MPI_INFO_NULL, &node_));
    int local_size = 0;
    MPI_CHECK(MPI_Comm_rank(node_, &slot_));
    MPI_CHECK(MPI_Comm_size(node_, &local_size));
    int bounds[] = {local_size, -local_size};
    MPI_CHECK(MPI_Allreduce(MPI_IN_PLACE, bounds, 2, MPI_INT, MPI_MAX, group));
    if (bounds[0] != -bounds[1] || bounds[0] == 1 || bounds[0] == size) {
        MPI_CHECK(MPI_Comm_free(&node_));
        prepared_ = true;
        return false;
    }

    // The same node-local slot must exist on each node. Sorting lanes by
    // node leader gives a common root numbering even on interleaved grids.
    static_assert(sizeof(std::array<int, 2>) == 2 * sizeof(int));
    std::vector<std::array<int, 2>> peers;
    std::vector<int> lane_ranks;
    try {
        detail::agree_local(group, "ddla: MPI broadcast topology", [&] {
            peers.resize(size);
            roots_.resize(size);
            lane_ranks.resize(size);
        });
    } catch (...) {
        reset(false);
        throw;
    }
    int leader = rank;
    MPI_CHECK(MPI_Bcast(&leader, 1, MPI_INT, 0, node_));
    const int location[] = {leader, slot_};
    MPI_CHECK(MPI_Allgather(location, 2, MPI_INT, peers.data(), 2, MPI_INT, group));
    int next = 0;
    for (int i = 0; i < size; ++i) {
        if (peers[i][0] == i) lane_ranks[i] = next++;
    }
    for (int i = 0; i < size; ++i)
        roots_[i] = {peers[i][1], lane_ranks[peers[i][0]]};
    MPI_CHECK(MPI_Comm_split(group, slot_, leader, &lane_));
    prepared_ = true;
    return true;
}

void MpiBroadcastPlan::broadcast(void* buffer, int bytes, int root) const
{
    const auto& source = roots_[root];
    if (slot_ == source.slot)
        MPI_CHECK(MPI_Bcast(buffer, bytes, MPI_BYTE, source.lane_rank, lane_));
    MPI_CHECK(MPI_Bcast(buffer, bytes, MPI_BYTE, source.slot, node_));
}

void MpiBroadcastPlan::reset(bool mpi_finalized)
{
    if (!mpi_finalized) {
        if (lane_ != MPI_COMM_NULL) MPI_CHECK(MPI_Comm_free(&lane_));
        if (node_ != MPI_COMM_NULL) MPI_CHECK(MPI_Comm_free(&node_));
    }
    lane_ = node_ = MPI_COMM_NULL;
    std::vector<Root>().swap(roots_);
    prepared_ = false;
}

namespace {
bool valid_buffer_rank(const DdlaHandle_t& h, CommScope scope, int rank)
{
    if (!h->initialized || rank < 0) return false;
    switch (scope) {
    case CommScope::Grid: return rank < h->nprocs;
    case CommScope::Row: return rank < h->npcols_;
    case CommScope::Col: return rank < h->nprows_;
    }
    return false;
}

std::size_t mpi_chunk(std::size_t bytes)
{
    return std::min(bytes, static_cast<std::size_t>(std::numeric_limits<int>::max()));
}
} // namespace

ddlaStatus_t ddlaBroadcast(const DdlaHandle_t& h, DdlaCommScope scope,
                           void* buffer, std::size_t bytes, int root)
{
    if (!h) return ddlaStatus_t::DDLA_STATUS_INVALID_HANDLE;
    if (!valid_buffer_rank(h, scope, root) || (bytes && !buffer))
        return ddlaStatus_t::DDLA_STATUS_INVALID_VALUE;

    MpiBroadcastPlan* plan = nullptr;
    if (h->backend == DdlaBackend::GPU && h->communication() == DdlaCommunication::MPI &&
        bytes >= MpiBroadcastPlan::minimum_bytes) {
        auto& candidate = h->buffer_broadcast_plans[static_cast<std::size_t>(scope)];
        if (candidate.prepare(Communicator::mpi_comm(h, scope))) {
            DDLA_CHECK(detail::synchronize_on(h, h->stream));
            plan = &candidate;
        }
    }

    auto* data = static_cast<unsigned char*>(buffer);
    for (std::size_t offset = 0; offset < bytes; ) {
        const auto count = mpi_chunk(bytes - offset);
        if (plan) plan->broadcast(data + offset, static_cast<int>(count), root);
        else h->communicator->bcast(h, scope, data + offset, count, MPI_BYTE, 1, root);
        offset += count;
    }
    return ddlaStatus_t::DDLA_STATUS_SUCCESS;
}

ddlaStatus_t ddlaExchange(const DdlaHandle_t& h, DdlaCommScope scope,
                          const void* send, void* recv, std::size_t bytes, int peer)
{
    if (!h) return ddlaStatus_t::DDLA_STATUS_INVALID_HANDLE;
    if (!valid_buffer_rank(h, scope, peer) || (bytes && (!send || !recv || send == recv)))
        return ddlaStatus_t::DDLA_STATUS_INVALID_VALUE;

    const auto* source = static_cast<const unsigned char*>(send);
    auto* dest = static_cast<unsigned char*>(recv);
    for (std::size_t offset = 0; offset < bytes; ) {
        const auto count = mpi_chunk(bytes - offset);
        h->communicator->sendrecv(h, scope, source + offset, count, peer,
                                  dest + offset, count, peer, MPI_BYTE, 1);
        offset += count;
    }
    return ddlaStatus_t::DDLA_STATUS_SUCCESS;
}

const Communicator* Communicator::get(DdlaBackend backend, DdlaCommunication mode) noexcept
{
    if (backend == DdlaBackend::CPU)
        return mode == DdlaCommunication::MPI ? &host_mpi_communicator() : nullptr;
#if DDLA_HAS_GPU
    if (backend == DdlaBackend::GPU) {
        static const MpiCommunicator<DdlaBackend::GPU> mpi;
        switch (mode) {
        case DdlaCommunication::MPI: return &mpi;
#ifdef DDLA_USE_CCL
        case DdlaCommunication::CCL: {
            static const CclCommunicator ccl;
            return &ccl;
        }
#endif
        default: return nullptr;
        }
    }
#else
    (void)mode;
#endif
    return nullptr;
}

} // namespace ddla
