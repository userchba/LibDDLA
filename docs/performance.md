# Tuning distributed calculations

Start with a correct run on the intended backend. Keep the matrix, precision
and number of physical cores or devices fixed while changing one setting.
The fastest configuration can change with matrix shape, process grid and
the fraction of eigenvectors requested.

| Symptom | First check | Next experiment |
|---|---|---|
| One busy core per CPU rank | [Binding and BLAS](#cpu-ranks-and-threads) | Compare fewer ranks with more threads at fixed core count. |
| GPU run fails in the first collective | [Device placement and transport](#gpu-communication) | Use CCL if MPI accepts only host buffers. |
| Distributed GEMM spends time on small local products | [Grid and K panels](#distributed-matrix-products) | Try a wider panel for AB and check peak memory. |
| Repeated solves refactor the same matrix | [Factor reuse](#linear-systems) | Factor once and solve for several right-hand sides. |
| Eigensolver spends time returning unused vectors | [Requested output](#hermitian-eigenproblems) | Reduce `nev` or request values only. |

## CPU ranks and threads

1. Initialize MPI with at least `MPI_THREAD_FUNNELED`. Check the returned
   level and call MPI-using routines from the initializing thread.
2. Bind each rank to a disjoint set of physical cores. For a hybrid run,
   start with one thread per bound core. Set affinity and thread variables
   **before** `ddlaSet`. A positive `DDLA_EIG_THREADS` takes precedence over
   `OMP_NUM_THREADS` for the handle's host worker budget. Repeat `ddlaSet`
   collectively if the binding or budget changes.
3. Check the BLAS loaded by the application. OpenMP-enabled host kernels
   and threaded BLAS are separate capabilities. A sequential BLAS can
   leave a single large GEMM on one core. On Linux check `ldd` on the
   executable and `libddla.so` in the job environment. Inspect the link
   command for static builds.

Without a positive override, LibDDLA accounts for overlapping CPU masks on
Linux when every node-local rank can query its affinity. Otherwise each rank
divides its available CPU count by the number of ranks on that node, rounding
down to at least one worker. A rank without an affinity mask uses
`std::thread::hardware_concurrency()` for that count. On macOS and other
systems without affinity detection, set the thread count explicitly because
the reported hardware count may exceed your allocation.

For example, on one node with 16 physical cores and Open MPI, replace
`./solver` with a program that sets up a four-rank grid:

```bash
unset DDLA_EIG_THREADS
export OMP_NUM_THREADS=4
export OMP_MAX_ACTIVE_LEVELS=1
# For threaded oneMKL, set MKL_NUM_THREADS=4.
# For pthread OpenBLAS, set OPENBLAS_NUM_THREADS=4.
mpirun -np 4 --map-by slot:PE=4 --bind-to core --report-bindings ./solver
```

OpenMP OpenBLAS uses `OMP_NUM_THREADS`. A separate pthread pool does not
obey OpenMP nesting limits. Check for inherited vendor overrides before
comparing runs. CPU `gemmBatched` can distribute independent products across
workers and temporarily limit a supported BLAS to one thread per product.
Some solver phases also adjust vendor thread counts. Avoid unrelated
concurrent BLAS calls in that process while these controls are active.

With OpenMP, CPU `trtrm` tiles products of order at least 512 when the
handle has at least two host workers. Tiles are 64 wide for matching
effective triangles below order 1024 and for any pair below order 2048
with more than eight workers. All other tiled cases use width 128.

CPU mixed GEMM considers rebalancing an uneven final wave of tiles at
four workers for contraction lengths of at least 512, and at five to eight
workers for lengths of at least 2048. Larger teams retain the original
grid. Eligible complex-left products can still write the result directly.

Tiled CPU `trtrm` and CPU mixed GEMM use `ScopedBlasThreads` to set a
recognized OpenBLAS or MKL thread count to one, restoring it on exit.
These settings are process-global.
Avoid overlapping unrelated BLAS calls in the same process during the guard.

See [CPU threads](../README.md#cpu-threads-openmp).

## HIP mixed GEMM and triangular products

The shape and pitch thresholds for the extra real-left layouts and the
interleaved complex-left GEMM were tuned on Hygon DCU (gfx906). The handle
records the architecture at device setup. Other HIP devices retain the
standard kernels and packed panels.

For opposite effective triangles, local GPU `trtrm` advances adjacent
workgroups along rows on gfx906. Large power-of-two leading dimensions
benefited from this order on that device. Other GPUs retain the original
column traversal. Matching triangles keep their triangular enumeration.

## GPU communication

Use a GPU handle for device data. Start with one rank per GPU and verify
the actual device mapping on each node. Reuse the handle and device buffers
across operations. Keep intermediate matrices on the device when the next
operation can consume them there.

| Setup | Choice | Check before scaling up |
|---|---|---|
| CPU handle | MPI | CPU computation uses host buffers even in a GPU-enabled build. |
| Hygon DCU | Use CCL (RCCL) with `DDLA_USE_CCL=ON`, even when MPI accepts device pointers. | Check that `ddlaGetCommunication(handle)` returns `DdlaCommunication::CCL`. See [DCU communication guidance](hip-dtk.md#device-communication-on-hygon-dcus). |
| GPU with host-only MPI | Build with `DDLA_USE_CCL=ON` and the matching NCCL or RCCL library. GPU handles then default to CCL. | MPI is still required for setup. Confirm the device collective succeeds. |
| Other GPUs with verified device-aware MPI | Try `DdlaCommunication::MPI`. This is the GPU default without CCL. | Validate device pointers with the production MPI stack, including a cross-node test for multi-node jobs. |

`ddlaCommunicationAvailable` checks library capability. It cannot verify
the MPI installation's device support. GPU MPI passes device buffers directly.
If neither transport is available, use a CPU handle with host data.

Read back `ddlaGetBackend(handle)` and `ddlaGetCommunication(handle)`.
After grid setup, change policy collectively between operations, before
preparing any transport-dependent resources. Avoid switching on each call.
See [communication modes](../README.md#communication-modes).

For slow GPU-aware MPI broadcasts, compare the default with
`DDLA_MPI_BCAST=flat` in a fresh run. The two-level route targets contiguous
broadcasts of at least 1 MiB across nodes with equal rank counts and at least
two ranks per node in the participating group. A single-node or CCL run
cannot exercise this comparison.

If direct GPU-aware MPI is slow on Hygon DCUs with Open MPI and UCX, compare
the same job with and without `UCX_MEMTYPE_CACHE=n` as described in the
[HIP/DTK troubleshooting note](hip-dtk.md#practical-tip-for-slow-direct-mpi-on-hygon-dcus).
This is a performance diagnostic only. Disabling the cache has not been
shown to fix [issue #38](https://github.com/userchba/LibDDLA/issues/38).
Verify the numerical result on every iteration.

For nontransposed `ptrtrm` on multi-node gfx906 device-aware MPI with both
grid dimensions above one, UU descends on column-major grids and LL descends
on row-major grids. This lets more ranks start the inter-node broadcasts
together. Grid setup checks once that every rank has a gfx906 device.
On row-major grids the B panel goes first in the workspace so the column
broadcast uses the base address.

On multi-node gfx906 2×4 grids, the row broadcast uses two pairwise rounds
for RCCL and for column-major MPI. With consecutive ranks split evenly
across two nodes in column-major order, MPI sends to the adjacent column
first, then both ranks send across nodes. RCCL sends to the opposite pair
first so only one copy crosses nodes. Other placements remain valid, but
the cost depends on rank placement, block size and transport.

On 2×2 and 2×4 CUDA grids, NCCL can collect a cycle of A panels in one
row all-gather and each pair of B panels in a column all-gather. The
workspace query includes up to one cycle per operand. When the combined
payload bound exceeds 64 MiB per rank or a full cycle is unavailable,
the code uses individual broadcasts. A cycle checks all packs before
communication and all updates before the next exchange or return.

To test both grid orders on a verified device-aware MPI stack, set `DDLA_PTRTRM_GPU_AWARE_MPI=1` on all ranks of
`test_api_grid_ptrtrm --grid 2x2` and `test_ptrtrm_panel_failure` across two
nodes. The variable affects only these tests.

## Distributed matrix products

Start with a near-square process grid for square matrices. For rectangular
inputs compare alternative factorizations of the same rank count. Rebuild
descriptors and redistribute the input correctly when changing the grid.
Check that each rank owns enough blocks to do useful work. A large descriptor
block can leave ranks idle on a short dimension.

`pgemm` selects AB, AC or BC automatically. If the selected algorithm is
AB, `DDLA_PGEMM_KPANEL` controls how many consecutive K entries to target
per local GEMM. All ranks must agree. This setting leaves the descriptor
and the algorithm choice unchanged.

| Test | Interpretation |
|---|---|
| Unset | AB targets 1,024 for `N,N` and one logical K block for a transposed or conjugate-transposed operand. |
| One K block | Use as a low-scratch comparison. A smaller positive value still processes at least one block. |
| Two, four or eight K blocks | Larger local GEMMs may help when K is long. Check memory and the slowest rank. The grid and K length cap the actual grouping. |

AB groups whole K blocks. The GPU overlaps communication and computation
with two panel slots, each capped at one rank's block-rounded share of K.
The synchronous CPU path uses one slot and can combine up to four shares,
depending on the grid. For example, with K = 4,096, 128-wide blocks and a
4 × 4 grid, one share spans 1,024 entries. A target of 2,048 can group 16
blocks on CPU but only eight on GPU. Increasing the target beyond the cap
leaves the grouping unchanged. AC and BC ignore the K-panel width.
See [algorithm selection](../README.md#distributed-matrix-multiplication).

If the consumer only reads one triangle, consider
[`pgemmt`](../README.md#products-updating-one-triangle). It preserves the
opposite triangle. A consumer that reads the entire product needs the other
entries too. A general product need not be symmetric.

## Linear systems

For repeated solves with the same general matrix, use `pgetrf` once and
`pgetrs` for each new right-hand side. Retain the factors and pivots on
the selected backend. For a Hermitian positive-definite matrix use
`ppotrf` and `ppotrs` with the same triangle. Check `info` before reusing
a factor. Keep a copy of the original inputs for residual checks.

If distributed pivoted LU spends substantial time factoring panels, compare
`DDLA_LU_PANEL=gather` with the default `inplace`. Gathering moves a
subpanel to a root for local factorization and needs extra communication
and root scratch. Check peak memory on that rank. Set the same mode on
every rank. A one-rank local factorization cannot test this trade-off.
Keep pivoting unless the matrix class justifies a different algorithm.
See [LU routines](../README.md#lu-factorization-solve-and-drivers).

## Hermitian eigenproblems

Choose the output before tuning `pheevd`. It overwrites the active input,
so restore A before each trial.

| Required result | Arguments | Effect |
|---|---|---|
| Eigenvalues only | `jobz='N'`, `nev=0` | Skip vector output and back-transformation. |
| Lowest `r` eigenvectors | `jobz='V'`, `nev=r`, `0 < r < n` | Size Z for at least `n × r`. The distributed paths redistribute and back-transform only the requested vectors. All n eigenvalues still return. |
| Full eigenbasis | `jobz='V'`, `nev=n` | Use this case to compare full-vector timings. |

On the single-rank local vendor path, a vector request still computes
the full eigenbasis with `syevd` or `heevd`. A smaller `nev` allows a
smaller Z buffer. When a copy is needed, only the first `nev` columns
are copied.

For the distributed one- and two-stage solvers, the default
`DDLA_EIG_TRIDIAGONAL=dc` computes the full tridiagonal eigenbasis by
divide and conquer. With `jobz='V'` and `0 < nev < n`, try
`DDLA_EIG_TRIDIAGONAL=selected` on every rank. Bisection and inverse
iteration can reduce tridiagonal vector work and storage. The dense
reduction still runs, so measure the complete solve. This option has no
effect on local vendor solves, values-only calls or full-vector requests.

Start with `DDLA_EIGEN_METHOD=auto` and clear inherited stage-specific
overrides. Even a nonempty `DDLA_EIG_CPU_ACCUM=0` can change automatic
selection. If the solve dominates runtime, compare `one_stage` and
`two_stage` on the same supported problem. Set the same method on every
rank. Forcing a method can bypass the automatic single-rank local solver.
See [method selection](../README.md#hermitian-eigensolver-method) and
[partial vectors](../README.md#partial-eigenvector-output).

### Batched GPU eigensolvers

For GPU `syevdBatched`, `heevdBatched`, `sygvdBatched`, and `hegvdBatched`,
`DDLA_EVD_ALGO` selects the internal eigensolver route (default `auto`):

- `1stage`: blocked tridiagonal reduction (multi-CTA cooperative panel when
  `batchCount` is smaller than the SM/CU count) + batched `STEDC` + 256-thread
  compact-WY back-transform.
- `2stage`: band reduction (`B = 32`) + persistent wavefront bulge chase +
  batched `STEDC` + wavefront compact-WY back-transform.
- `loop`: vendor single-matrix `heevd`/`syevd` over `DdlaStream` solver lanes
  (up to four lanes on CUDA; capped at one lane on HIP for `n >= 1024` because
  DTK 25.04 `hipSOLVER` retains multi-GiB per-handle buffers).
- `auto`: keeps `n <= 32` on single-block LDS kernels; uses `loop` for
  `(n >= 768 && batchCount <= 4) || (n >= 1024 && batchCount <= 8)` on CUDA or
  `(n >= 768 && batchCount == 1) || (n >= 1536 && batchCount <= 2)` on HIP;
  uses `1stage` for `n <= 512 || (n <= 768 && batchCount <= 8) || (n <= 1024 && batchCount <= 4)`;
  on HIP also uses `1stage` for partial vectors with `513 <= n <= 544` and
  `floor(n/4) <= nev <= floor(n/3)` for double (batch 32 through 64) and
  complex double (batch 32 or 64). Other cases use `2stage`.

The [0.0.8 measurements](releases/performance-0.0.8/README.md#batched-eigensolvers)
show how automatic dispatch performed on gfx906 and V100 for a fixed batch
of 32 and for partial-vector cases at order 536.

For stage timings on custom GPU routes above n=32, set `DDLA_EVD_PROFILE=1`.
S1 is the reduction, S2 the two-stage band chase, S3 the tridiagonal solve,
and S4 the vector back-transform (S4c and S4w on two-stage). Unset the
variable before benchmarking since profiling synchronizes the stream.
Restore the input matrix between solves and synchronize before stopping
the timer. Both routes compute all eigenvalues even for partial vectors.

When `DDLA_EVD_ALGO` is set, compare `1stage`, `2stage`, and `loop` with the
same `n`, `nev`, and `batchCount`, and verify residuals before keeping an
override.

## Verify a configuration

With `BUILD_TESTS=ON` and four local MPI slots, check the CPU GEMM example
from the repository root. Substitute your build directory for `build`.

```bash
cmake --build build --target test_cpu_pgemm
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
unset DDLA_PGEMM_KPANEL
ctest --test-dir build -R '^test_cpu_pgemm_mpi4$' --output-on-failure
DDLA_PGEMM_KPANEL=128 ctest --test-dir build -R '^test_cpu_pgemm_mpi4$' --output-on-failure
```

## Compare performance

Build both benchmarks with `BUILD_TESTS=ON`. Use four MPI slots and keep
the same binding and thread settings across trials. The examples use
matrices of order 4,096 on a 2 × 2 process grid.

```bash
cmake --build build --target benchmark_pgemm_branches benchmark_pheevd
```

### Sweep the GEMM panel width

`benchmark_pgemm_branches` exercises internal algorithms, including ones
that the public dispatcher might skip. The first argument selects `cpu`
or, in a GPU-enabled build, `gpu`.

```bash
for width in 128 256 512 1024; do
  echo "K panel target $width"
  DDLA_PGEMM_KPANEL=$width mpirun -np 4 build/tests/benchmark_pgemm_branches \
    cpu 2 2 4096 4096 4096 N N 128 5 d
done
```

Compare the `RESULT` rows with `AB` in the first algorithm column. The
last four fields give the requested branch, automatic choice, median
elapsed seconds over five repetitions and maximum discrepancy from AB.
Check the `auto` rows to see how the public choice behaves.

### Compare full-vector eigensolvers

`benchmark_pheevd` uses the CPU in a CPU-only build and the GPU in a
CUDA or HIP build. For the GPU case, allocate a device per rank and
verify the transport first. Use a fresh shell or unset the GEMM override.

```bash
unset DDLA_PGEMM_KPANEL
for method in one_stage two_stage; do
  DDLA_EIGEN_METHOD=$method mpirun -np 4 build/tests/benchmark_pheevd \
    --grid 2x2 --nb 64 --reps 3 --check 4096
done
```

Require `ok` and inspect `resid` and `ortho` before comparing `time_med`
in the `PHEEVD_BENCH` lines. This benchmark requests all vectors, so it
cannot measure the partial-vector `selected` route.

### Check the application

Use the production dimensions and transpose flags when deciding which
settings to keep. Warm up first, separate setup and transfers
from repeated calls, and measure the full application too. Synchronize the
handle before stopping a GPU timer and compare the maximum elapsed time
over ranks. Record peak host memory and per-device memory.

Check the product against a reference, the solve residual `A X − B`, or
the eigenpair residual `A Z − Z Λ` and orthogonality `Zᴴ Z − I` as appropriate.
Use the same precision-aware tolerances throughout. Eigenvectors can differ
by phase or by rotations within a degenerate subspace.
