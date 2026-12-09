#include "ddla_connector.h"
#include "ddla_stream.h"
#include "mpi_test_init.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <vector>

namespace {
using namespace ddla;
constexpr std::size_t bytes = MpiBroadcastPlan::minimum_bytes;

void require(bool value, const char* reason)
{
    if (!value) throw std::runtime_error(reason);
}

std::vector<unsigned char> payload(int root)
{
    std::vector<unsigned char> data(bytes);
    for (std::size_t i = 0; i < data.size(); ++i)
        data[i] = static_cast<unsigned char>((i * 13 + i / 311 + root * 19) % 251);
    return data;
}

void check_plan(MPI_Comm group, bool hierarchical)
{
    MpiBroadcastPlan plan;
    require(plan.prepare(group) == hierarchical, "wrong topology selected");
    require(plan.prepare(group) == hierarchical, "wrong cached topology selected");
    if (hierarchical) {
        int rank = 0, size = 0;
        MPI_CHECK(MPI_Comm_rank(group, &rank));
        MPI_CHECK(MPI_Comm_size(group, &size));
        for (int root = 0; root < size; ++root) {
            const auto expected = payload(root);
            std::vector<unsigned char> actual(bytes, 0xff);
            if (rank == root) actual = expected;
            plan.broadcast(actual.data(), static_cast<int>(bytes), root);
            require(actual == expected, "two-level broadcast payload mismatch");
        }
    }
    plan.reset(false);
}

void check_topology(MPI_Comm node, int rank, int size, bool two_nodes)
{
    check_plan(node, false);
    if (!two_nodes) return;
    int slot = 0, local = 0;
    MPI_CHECK(MPI_Comm_rank(node, &slot));
    MPI_CHECK(MPI_Comm_size(node, &local));
    require(size == 8 && local == 4, "two-node test requires four ranks per node");
    check_plan(MPI_COMM_WORLD, true);

    int leader = rank;
    MPI_CHECK(MPI_Bcast(&leader, 1, MPI_INT, 0, node));
    MPI_Comm interleaved = MPI_COMM_NULL;
    MPI_CHECK(MPI_Comm_split(MPI_COMM_WORLD, 0, slot * size + leader, &interleaved));
    check_plan(interleaved, true);
    MPI_CHECK(MPI_Comm_free(&interleaved));

    MPI_Comm uneven = MPI_COMM_NULL;
    MPI_CHECK(MPI_Comm_split(MPI_COMM_WORLD, rank == size - 1 ? MPI_UNDEFINED : 0, rank, &uneven));
    if (uneven != MPI_COMM_NULL) {
        check_plan(uneven, false);
        MPI_CHECK(MPI_Comm_free(&uneven));
    }
}

void check_buffers(DdlaHandle_t handle, CommScope scope)
{
    const auto group = Communicator::mpi_comm(handle, scope);
    int rank = 0, size = 0;
    MPI_CHECK(MPI_Comm_rank(group, &rank));
    MPI_CHECK(MPI_Comm_size(group, &size));
    DDLA_CHECK(ddlaBroadcast(handle, scope, nullptr, 0, 0));
    constexpr auto invalid = ddlaStatus_t::DDLA_STATUS_INVALID_VALUE;
    require(ddlaBroadcast(handle, scope, nullptr, 0, size) == invalid, "invalid root accepted");
    require(ddlaBroadcast(handle, scope, nullptr, bytes, 0) == invalid, "invalid buffer accepted");
    void* buffer = nullptr;
    DDLA_CHECK(ddlaMalloc(handle, &buffer, bytes));
    for (const auto width : {std::size_t{31}, bytes}) {
        for (int root = 0; root < size; ++root) {
            const auto expected = payload(root);
            std::vector<unsigned char> actual(bytes, 0xff);
            if (rank == root) std::copy_n(expected.begin(), width, actual.begin());
            DDLA_CHECK(ddlaMemcpy(handle, buffer, actual.data(), bytes));
            DDLA_CHECK(ddlaBroadcast(handle, scope, buffer, width, root));
            DDLA_CHECK(ddlaMemcpy(handle, actual.data(), buffer, bytes));
            DDLA_CHECK(ddlaSynchronize(handle));
            require(std::equal(actual.begin(), actual.begin() + width, expected.begin()),
                    "public broadcast payload mismatch");
            require(std::all_of(actual.begin() + width, actual.end(),
                                [](unsigned char value) { return value == 0xff; }),
                    "public broadcast changed bytes outside the panel");
        }
    }
    DDLA_CHECK(ddlaFree(handle, buffer));
}

void check_public(DdlaBackend backend, int size)
{
    DdlaHandle_t handle = nullptr;
    DDLA_CHECK(ddlaInit(handle, backend));
    DDLA_CHECK(ddlaSetCommunication(handle, DdlaCommunication::MPI));
    for (const bool flat : {true, false}) {
        if (flat) setenv("DDLA_MPI_BCAST", "flat", 1);
        else unsetenv("DDLA_MPI_BCAST");
        DDLA_CHECK(ddlaSet(handle, MPI_COMM_WORLD, 1, size, 'R'));
        check_buffers(handle, CommScope::Row);
        DDLA_CHECK(ddlaSet(handle, MPI_COMM_WORLD, size, 1, 'C'));
        check_buffers(handle, CommScope::Col);
        check_buffers(handle, CommScope::Grid);
    }
    DDLA_CHECK(ddlaDestroy(handle));
}
} // namespace

int main(int argc, char** argv)
{
    ddla_test_mpi_init(&argc, &argv);
    try {
        bool gpu = false, two_nodes = false;
        for (int i = 1; i < argc; ++i) {
            if (std::strcmp(argv[i], "--gpu-aware-mpi") == 0) gpu = true;
            else if (std::strcmp(argv[i], "--two-nodes") == 0) two_nodes = true;
            else throw std::invalid_argument("usage: test_buffer_broadcast [--two-nodes] [--gpu-aware-mpi]");
        }
        int rank = 0, size = 0;
        MPI_CHECK(MPI_Comm_rank(MPI_COMM_WORLD, &rank));
        MPI_CHECK(MPI_Comm_size(MPI_COMM_WORLD, &size));
        MPI_Comm node = MPI_COMM_NULL;
        MPI_CHECK(MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, rank, MPI_INFO_NULL, &node));
        unsetenv("DDLA_MPI_BCAST");
        check_topology(node, rank, size, two_nodes);
        MPI_CHECK(MPI_Comm_free(&node));
        check_public(gpu ? DdlaBackend::GPU : DdlaBackend::CPU, size);
        if (rank == 0) std::cout << "Buffer broadcast checks passed\n";
    } catch (const std::exception& e) {
        std::cerr << "Buffer broadcast: " << e.what() << '\n';
        MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
    }
    MPI_Finalize();
    return 0;
}
