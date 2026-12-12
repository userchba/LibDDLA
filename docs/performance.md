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
   `OMP_NUM_THREADS` for the handle's host worker budget. Without either,
   LibDDLA estimates the budget from CPU affinity. Repeat `ddlaSet`
   collectively if the binding or budget changes.
3. Check the BLAS loaded by the application. OpenMP-enabled host kernels
   and threaded BLAS are separate capabilities. A sequential BLAS can
   leave a single large GEMM on one core. On Linux check `ldd` on the
   executable and `libddla.so` in the job environment. Inspect the link
   command for static builds.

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
See [CPU threads](../README.md#cpu-threads-openmp).

## GPU communication

Use a GPU handle for device data. Start with one rank per GPU and verify
the actual device mapping on each node. Reuse the handle and device buffers
across operations. Keep intermediate matrices on the device when the next
operation can consume them there.

| Setup | Choice | Check before scaling up |
|---|---|---|
| CPU handle | MPI | CPU computation uses host buffers even in a GPU-enabled build. |
| GPU with host-only MPI | Build with `DDLA_USE_CCL=ON` and the matching NCCL or RCCL library. GPU handles then default to CCL. | MPI is still required for setup. Confirm the device collective succeeds. |
| GPU with verified device-aware MPI | Try `DdlaCommunication::MPI`. This is the GPU default without CCL. | Validate device pointers with the production MPI stack, including a cross-node test for multi-node jobs. |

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

For a K block of 128, try 128, 256, 512 and 1,024 in separate runs.
If timings do not move, the grid may already cap the grouping or the
automatic route may be AC or BC. Those routes ignore the K-panel width.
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

| Required result | Arguments | Work saved |
|---|---|---|
| Eigenvalues only | `jobz='N'`, `nev=0` | Skip vector output and back-transformation. |
| Lowest `r` eigenvectors | `jobz='V'`, `nev=r`, `0 < r < n` | Size Z for at least `n × r` and limit vector redistribution and back-transformation. All n eigenvalues still return. |
| Full eigenbasis | `jobz='V'`, `nev=n` | Use this case to compare full-vector timings. |

Start with `DDLA_EIGEN_METHOD=auto` and clear inherited stage-specific
overrides. Even a nonempty `DDLA_EIG_CPU_ACCUM=0` can change automatic
selection. If the solve dominates runtime, compare `one_stage` and
`two_stage` on the same supported problem. Set the same method on every
rank. Forcing a method can bypass the automatic single-rank local solver.
See [method selection](../README.md#hermitian-eigensolver-method) and
[partial vectors](../README.md#partial-eigenvector-output).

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

These are correctness checks. For performance decisions use the production
dimensions and transpose flags. Warm up first, separate setup and transfers
from repeated calls, and measure the full application too. Synchronize the
handle before stopping a GPU timer and compare the maximum elapsed time
over ranks. Record peak host memory and per-device memory.

Check the product against a reference, the solve residual `A X − B`, or
the eigenpair residual `A Z − Z Λ` and orthogonality `Zᴴ Z − I` as appropriate.
Use the same precision-aware tolerances throughout. Eigenvectors can differ
by phase or by rotations within a degenerate subspace.
