# Checking repeated HIP buffer transfers across two nodes

This diagnostic isolates a stale payload observed on `df_dcu`. It calls HIP and
MPI directly, with an optional RCCL control. It does not link LibDDLA.
[Issue #38](https://github.com/userchba/LibDDLA/issues/38) describes a separate
timeout or protection error in transposed PGEADD. A transfer can finish with
a success code and still deliver the wrong values.

## Test design

Each rank allocates two 192 KiB device buffers once and keeps them until all
three exchanges finish. Each step rewrites **both entire buffers** with
blocking host-to-device copies. The receive buffer starts at −1. Element
`i` of the send buffer is `1000000 * rank + 100000 * step + i + 1`, with
steps numbered from zero.

- Each rank sends 2,048 doubles (16 KiB) to its peer and receives at the
  base of its own receive buffer. The default send offset is `0x6300`
  bytes (3,168 doubles). The `base` argument sets the offset to zero.
- Both ranks call `hipDeviceSynchronize()` before the MPI barrier.
  No device write is pending when the exchange starts. MPI uses blocking
  `MPI_Sendrecv` with a different tag for each step. The RCCL build uses
  grouped send and receive on the default stream. Both paths synchronize
  the device before copying results back to the host.
- Check every received value, the untouched receive tail and the full send
  buffer before reuse. The ranks combine failures with a host-side
  `MPI_Allreduce`. Exit code 3 indicates a validation failure. An API
  error aborts the test separately.

## Build and launch

Request `--nodes=2 --ntasks-per-node=1 --cpus-per-task=2 --gres=dcu:1 --mem=6G`
from Slurm. Verify that each rank sees only its assigned DCU.
Use a clean shell with the matching DTK, UCX and Open MPI libraries on the
loader path. Set `ROCM_PATH` to the DTK installation, `UCX_PREFIX` to the UCX
installation, and use the matching `mpicxx` and `mpirun`. The MPI build
requires no RCCL. The control uses MPI for setup and host synchronization
only. Run the following as a dedicated Bash batch script from the repository
root or save the [source](#standalone-source) as `exchange.cpp` and skip
the extraction step.

Each launch uses [GNU timeout](https://www.gnu.org/software/coreutils/manual/html_node/timeout-invocation.html).
Set `EXCHANGE_TIMEOUT_SEC` to a positive integer to override the 120-second
limit. Allow another 10 seconds for shutdown before a forced kill. Give
the Slurm job enough time for compilation and all seven launches.

```bash
set -e
limit=${EXCHANGE_TIMEOUT_SEC:-120}
if ! [[ $limit =~ ^[1-9][0-9]*$ ]]; then
    echo "EXCHANGE_TIMEOUT_SEC must be a positive integer" >&2
    exit 2
fi
awk '/^```cpp$/ {copy=1; next} /^```$/ && copy {exit} copy' docs/hip-mpi-reproducer.md >exchange.cpp
flags=(-std=c++17 -O2 -D__HIP_PLATFORM_AMD__ -I"$ROCM_PATH/include" -L"$ROCM_PATH/lib")
mpicxx "${flags[@]}" exchange.cpp -lamdhip64 -o mpi-exchange
mpicxx "${flags[@]}" -DUSE_RCCL exchange.cpp -lrccl -lamdhip64 -o rccl-exchange

export PRTE_MCA_plm_slurm_args=--overlap
export OMPI_MCA_pml=ucx OMPI_MCA_coll='^hcoll'
export OMPI_MCA_pml_ucx_tls=any OMPI_MCA_pml_ucx_devices=any
export UCX_MODULE_DIR="$UCX_PREFIX/lib/ucx" UCX_WARN_UNUSED_ENV_VARS=n
export UCX_TLS=rc,sm,self,rocm UCX_NET_DEVICES=mlx5_0:1
export UCX_MEMTYPE_CACHE=try UCX_MEMTYPE_REG_WHOLE_ALLOC_TYPES=rocm
export UCX_RNDV_SCHEME=get_zcopy UCX_RNDV_THRESH=8192 UCX_ZCOPY_THRESH=16384
export UCX_IB_GPU_DIRECT_RDMA=try
export OMP_NUM_THREADS=1 OMP_DYNAMIC=FALSE OPENBLAS_NUM_THREADS=1 DDLA_EIG_THREADS=1
export NCCL_DEBUG=WARN
unset HSA_ENABLE_SDMA HSA_FORCE_FINE_GRAIN_PCIE UCX_IB_RCACHE_ADDR_ALIGN
unset UCX_RCACHE_ENABLE UCX_IB_REG_METHODS UCX_PROTO_ENABLE
result=0
run_case() {
    local label=$1 rc=0
    shift
    timeout -k 10s "${limit}s" mpirun -np 2 --map-by ppr:1:node --bind-to none "$@" || rc=$?
    printf '%s exit=%d\n' "$label" "$rc"
    case $rc in
        0) ;;
        3) result=3 ;;  # Keep the validation failure while running the controls.
        *) exit "$rc" ;;
    esac
}

for mode in interior base; do
    set --
    if [[ $mode == base ]]; then set -- base; fi
    run_case "$mode MPI" ./mpi-exchange "$@"
    UCX_IB_GPU_DIRECT_RDMA=no run_case "$mode MPI control" ./mpi-exchange "$@"
    run_case "$mode RCCL" ./rccl-exchange "$@"
done
run_case "interior MPI repeat" ./mpi-exchange
exit "$result"
```

Every launch prints its exit code. A clean run returns `0`. The program
returns `3` for a validation failure. Check the rank output to identify
stale data. The script runs the remaining controls and retains that failure
even if they pass. Any other nonzero status stops the script immediately
and takes precedence over a previous `3`.

A timeout normally returns `124`. Status `137` indicates a forced kill
and can also have other causes. **Do not resume the sequence after a
timeout.** The launcher exiting does not guarantee that remote ranks have
exited. From outside the job, check `squeue --steps -j JOB_ID` and
`sacct -j JOB_ID --format=JobID,JobName,State,ExitCode`. Cancel the
dedicated job with `scancel JOB_ID` if steps linger. Confirm the job and
its steps have finished and the allocation has been released before
restarting the full comparison in a fresh allocation.

Use the same allocation for every launch and compare the printed host and
PCI mappings. Check that the selected InfiniBand port is active on both
nodes. The UCX settings here reproduce the test configuration. See the
[DCU guidance](hip-dtk.md#device-communication-on-hygon-dcus) for production.

## Earlier observation

In the original four-rank run (Slurm job 23685321), ranks 0 and 1 shared
node A, and ranks 2 and 3 shared node B. Ranks 1 and 2 exchanged 16 KiB
from offset `0x6300` to the receive base. The other ranks participated in
host synchronization. The stack used DTK 25.04.3, GCC 9.3.1, Open MPI
5.0.11 and UCX 1.23.0 with whole-allocation registration for ROCm.
Both the full-buffer readback and a separate 16 KiB readback gave the
same first element.

| Step | Rank 1 expected | Rank 1 read | Rank 2 expected | Rank 2 read |
|---:|---:|---:|---:|---:|
| 0 | 2003169 | 2003169 | 1003169 | 1003169 |
| 1 | 2103169 | 2103169 | 1103169 | 1103169 |
| 2 | 2203169 | 2103169 | 1203169 | 1103169 |

That run used `MPI_STATUS_IGNORE` and did not record individual MPI return
codes. The two-rank program below records them explicitly. It uses a
different tag at each step and omits the registration tracer.

## Two-rank results

Slurm job 23734335 used the same test cases on `df_dcu` with
`timeout -k 5s 42s`. No launch timed out. Each launch used
the same two nodes and assigned DCUs, with fresh processes and allocations.
Rank 0 ran on node A and rank 1 on node B. On each host, the launcher
restored the local Slurm assignment (`HIP_VISIBLE_DEVICES=0` and
`ROCR_VISIBLE_DEVICES=0` here). Logical device 0 was `0000:04:00.0` on
each of the two hosts.

| Component | Observed on both nodes |
|---|---|
| DCU and kernel | `gfx906:sramecc-:xnack-`, device ID `66a1`, Linux `3.10.0-957.el7.x86_64` |
| Kernel modules | `amdgpu` 5.6.20a, `mlx5_core` 5.3-1.0.0 |
| DTK and HIP | DTK 25.04.3, `hipDriverGetVersion` and `hipRuntimeGetVersion` both returned 60325422, `libhsa-runtime64.so.1.5.0` |
| Toolchain | GCC 9.3.1, Open MPI 5.0.11 with ROCm and UCX, UCX 1.23.0 with ROCm, verbs and multithreading |
| Runtime checks | `MPIX_Query_rocm_support()=1`, `MPI_THREAD_MULTIPLE` provided, RCCL `ncclGetVersion` reported 22203 |

The table shows the first double received. The two MPI columns differ only
in `UCX_IB_GPU_DIRECT_RDMA`. For **every** MPI row in both columns,
`MPI_Sendrecv` returned `MPI_SUCCESS` (0), `MPI_Get_count` returned a
count of 2,048 doubles, and the source and tag matched the table.
The program checks the [MPI_Sendrecv return code](https://docs.open-mpi.org/en/main/man-openmpi/man3/MPI_Sendrecv.3.html)
for errors. The RCCL control has no MPI receive status.

| Send offset (bytes) | Rank | Step | Expected | MPI `try` | MPI `no` | RCCL | MPI source | MPI tag |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0x6300 | 0 | 0 | 1003169 | 1003169 | 1003169 | 1003169 | 1 | 0 |
| 0x6300 | 1 | 0 | 3169 | 3169 | 3169 | 3169 | 0 | 0 |
| 0x6300 | 0 | 1 | 1103169 | 1103169 | 1103169 | 1103169 | 1 | 1 |
| 0x6300 | 1 | 1 | 103169 | 103169 | 103169 | 103169 | 0 | 1 |
| 0x6300 | 0 | 2 | 1203169 | **1103169** | 1203169 | 1203169 | 1 | 2 |
| 0x6300 | 1 | 2 | 203169 | **103169** | 203169 | 203169 | 0 | 2 |
| 0x0 | 0 | 0 | 1000001 | 1000001 | 1000001 | 1000001 | 1 | 0 |
| 0x0 | 1 | 0 | 1 | 1 | 1 | 1 | 0 | 0 |
| 0x0 | 0 | 1 | 1100001 | 1100001 | 1100001 | 1100001 | 1 | 1 |
| 0x0 | 1 | 1 | 100001 | 100001 | 100001 | 100001 | 0 | 1 |
| 0x0 | 0 | 2 | 1200001 | **1100001** | 1200001 | 1200001 | 1 | 2 |
| 0x0 | 1 | 2 | 200001 | **100001** | 200001 | 200001 | 0 | 2 |

In step 2 with `try`, **all 2,048 doubles on each rank matched step 1**
at both offsets. A second launch at `0x6300` reproduced the same result.
These three runs exited with validation code 3. Both `no` launches and
both RCCL launches passed every element check and exited with code 0.
The send buffers and the untouched receive tails were intact in all runs.

The stale values also appeared at the allocation base. This observation
is separate from the PGEADD protection error. The `try` setting allows
direct RDMA when available. It does not prove which path a transfer took
or identify the component responsible. These controls apply only to the
stack, mapping and transfer sizes tested here.

## Standalone source

```cpp
#include <mpi.h>
#include <hip/hip_runtime_api.h>
#ifdef USE_RCCL
#include <rccl/rccl.h>
#endif
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static void check(int rc, const char *call) {
    if (rc == 0) return;
    std::fprintf(stderr, "%s failed (rc=%d)\n", call, rc);
    MPI_Abort(MPI_COMM_WORLD, 2);
    std::abort();
}
#define CHECK(call) check((call), #call)

int main(int argc, char **argv) {
    int provided, rank, size;
    if (MPI_Init_thread(&argc, &argv, MPI_THREAD_MULTIPLE, &provided) != MPI_SUCCESS)
        return 2;
    MPI_Comm world = MPI_COMM_WORLD;
    CHECK(MPI_Comm_set_errhandler(world, MPI_ERRORS_RETURN));
    CHECK(MPI_Comm_rank(world, &rank));
    CHECK(MPI_Comm_size(world, &size));
    if (size != 2 || provided < MPI_THREAD_MULTIPLE) MPI_Abort(world, 2);
    const int peer = 1 - rank;
    constexpr int cap = 24576, count = 2048;
    constexpr size_t bytes = cap * sizeof(double);
    static_assert(sizeof(double) == 8, "requires 8-byte doubles");
    if (argc > 2 || (argc == 2 && std::strcmp(argv[1], "base") != 0)) MPI_Abort(world, 2);
    const int offset = argc == 1 ? 0x6300 / 8 : 0;
    CHECK(hipSetDevice(0));
    char host[MPI_MAX_PROCESSOR_NAME], pci[32];
    int length;
    CHECK(MPI_Get_processor_name(host, &length));
    CHECK(hipDeviceGetPCIBusId(pci, sizeof pci, 0));
    std::printf("rank=%d host=%s device=0 pci=%s send_offset=%d\n",
                rank, host, pci, offset * 8);
    double *send, *recv;
    CHECK(hipMalloc((void **)&send, bytes));
    CHECK(hipMalloc((void **)&recv, bytes));
    std::vector<double> src(cap), dst(cap), verify(cap);
#ifdef USE_RCCL
    ncclUniqueId id;
    if (rank == 0) CHECK(ncclGetUniqueId(&id));
    CHECK(MPI_Bcast(&id, sizeof id, MPI_BYTE, 0, world));
    ncclComm_t comm;
    CHECK(ncclCommInitRank(&comm, size, id, rank));
#endif
    int failed = 0;
    for (int t = 0; t < 3; ++t) {
        for (int i = 0; i < cap; ++i) {
            src[i] = rank * 1000000 + t * 100000 + i + 1;
            dst[i] = -1;
        }
        CHECK(hipMemcpy(send, src.data(), bytes, hipMemcpyHostToDevice));
        CHECK(hipMemcpy(recv, dst.data(), bytes, hipMemcpyHostToDevice));
        CHECK(hipDeviceSynchronize());
        CHECK(MPI_Barrier(world));
#ifdef USE_RCCL
        CHECK(ncclGroupStart());
        CHECK(ncclSend(send + offset, count, ncclDouble, peer, comm, nullptr));
        CHECK(ncclRecv(recv, count, ncclDouble, peer, comm, nullptr));
        CHECK(ncclGroupEnd());
#else
        MPI_Status status;
        int rc = MPI_Sendrecv(send + offset, count, MPI_DOUBLE, peer, t,
                              recv, count, MPI_DOUBLE, peer, t, world, &status);
        CHECK(rc);
        int received;
        CHECK(MPI_Get_count(&status, MPI_DOUBLE, &received));
        std::printf("rank=%d step=%d rc=%d source=%d tag=%d count=%d\n",
                    rank, t, rc, status.MPI_SOURCE, status.MPI_TAG, received);
        if (status.MPI_SOURCE != peer || status.MPI_TAG != t || received != count)
            failed = 1;
#endif
        CHECK(hipDeviceSynchronize());
        CHECK(hipMemcpy(dst.data(), recv, bytes, hipMemcpyDeviceToHost));
        CHECK(hipMemcpy(verify.data(), send, bytes, hipMemcpyDeviceToHost));
        const int first = peer * 1000000 + t * 100000 + offset + 1;
        int bad = 0, guard = 0, changed = 0, previous = 0;
        for (int i = 0; i < cap; ++i) {
            if (i < count) {
                bad += dst[i] != first + i;
                previous += t > 0 && dst[i] == first + i - 100000;
            } else {
                guard += dst[i] != -1;
            }
            changed += verify[i] != src[i];
        }
        std::printf("rank=%d step=%d expected=%d actual=%.0f bad=%d previous=%d guard=%d changed=%d\n",
                    rank, t, first, dst[0], bad, previous, guard, changed);
        std::fflush(stdout);
        if (bad || guard || changed) failed = 1;
        CHECK(MPI_Allreduce(MPI_IN_PLACE, &failed, 1, MPI_INT, MPI_MAX, world));
    }
#ifdef USE_RCCL
    CHECK(ncclCommDestroy(comm));
#endif
    CHECK(hipFree(recv));
    CHECK(hipFree(send));
    if (MPI_Finalize() != MPI_SUCCESS) return 2;
    return failed ? 3 : 0;
}
```
