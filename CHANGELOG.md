# Changelog

## 0.0.8 — in preparation

Changes since `v0.0.7`. Read the [upgrade guide](docs/releases/0.0.8.md)
before deploying a GPU build. The [performance report](docs/releases/performance-0.0.8/README.md)
includes timings, error measurements and the benchmark driver.

### Breaking change

- Removed `HostStagedMPI` and its Fortran and Python selectors. GPU
  communication requires GPU-aware MPI or a build with NCCL/RCCL. Mode
  `1` is invalid. MPI and CCL retain values `0` and `2`.

### Added

- Batched standard and generalized symmetric and Hermitian eigensolvers,
  Cholesky factorization, triangular solves and matrix completion.
- Distributed `pheevd_target` for eigenpairs near a real shift and
  `pheevd_krylov` for restarted Krylov–Schur iteration.
- Local and distributed vector and matrix-vector routines, distributed LU
  and Cholesky inversion, and trace-truncated pivoted Cholesky (`ppstrf`).
- Public grid, row and column buffer operations (`ddlaBroadcast` and
  `ddlaExchange`), cross-grid redistribution and the `DDLA_HAS_CCL` macro.

### Fixes and performance

- GPU batched eigensolvers parallelize tridiagonal merges and limit the
  final eigenvector construction to the requested columns.
- Distributed GEMM chooses a lower-traffic schedule for long NN products.
  Distributed triangular and QR operations reuse panels and workspace.
- CPU generalized eigensolvers enforce LAPACK workspace minima when the
  library reports insufficient space for a single matrix or a batch.
- HIP local symmetric and Hermitian eigensolvers initialize vendor workspace
  before hipSOLVER calls to avoid faults seen with DTK 25.04 on gfx906.
- Avoid overflow in block-cyclic index arithmetic. Regression tests reject
  nonfinite errors in values-only distributed eigensolver results.
- Restore macOS CPU builds with optional BLAS thread controls. Keep direct
  GPU MPI traffic opt-in in the GPU initialization recovery test.

## 0.0.7 — 2026-11-22

Changes since `v0.0.6`. This release changes public signatures and memory
contracts. Rebuild downstream applications; see the
[migration and release guide](docs/releases/0.0.7.md) before upgrading.

### Added

- Mixed real/complex fixed-size batched GEMM, mixed variable-size batched
  GEMM, triangular-output GEMM, and symmetric/Hermitian products, including
  distributed variants. Matching real coefficients can scale complex matrix
  regions through `scal`, `pscal` and `scalBatched`.
- Local/distributed diagonal multiplication, triangular products, triangular
  memory operations, symmetric/Hermitian completion and diagonal log determinants.
- Local/distributed pivoted LDLT factorizations and solves; distributed QR
  least-squares; Q application/generation; local/distributed LQ and RQ.
- Distributed SVD with distributed bidiagonal factors and an opt-in QR
  reduction for eligible tall/wide problems.
- Distributed one-stage/two-stage Hermitian eigensolvers with adaptive method
  selection and a required eigenvector count, local SYEVD/HEEVD/STEDC, and
  generalized Hermitian-definite solvers. `phegst` can reuse a Cholesky factor.
- Opt-in Chebyshev-filtered partial Hermitian solver and opt-in selected
  tridiagonal eigenvectors for partial one-stage/two-stage solves.
- Per-handle runtime communication selection: MPI, host-staged MPI and
  compiled-in GPU collectives. Explicit-queue transfers support panel pipelining.
- Reusable internal check/query/run workspaces, transport-cache sizing and
  allocation diagnostics; generated public dispatch consistency checks and
  relocated installed-package tests.

### Changed and incompatible

Spectral APIs added after the 0.0.6 tag also evolved during development; their
final contracts below supersede intermediate `develop` interfaces.

- Every build includes CPU support; CUDA or HIP optionally adds one GPU backend.
  Public computational templates take scalar types only. Handles require an
  explicit CPU/GPU choice at initialization. Public consumers need C++11;
  building the implementation still requires C++17.
- Public GPU capability is expressed by `DDLA_HAS_GPU`; obsolete CPU capability
  guards and private backend definitions are unnecessary for public consumers.
- Distributed LU pivots use handle-selected memory, including GPU device memory.
- `ppotrf` returns `void` and reports through `info`; obsolete head correction
  arguments and behavior are removed. Rectangular process grids are supported.
- Distributed QR and QL have separate public entries. `transport_block` is
  removed; panel redistribution uses `pgeadd`.
- `pheevd` and its one-/two-stage entries require `nev` after `n`. They still
  return all `n` eigenvalues and only the requested lowest `nev` eigenvectors.
- `pstedc` takes a required `nblk`, supports values/vectors modes and returns
  row-distributed eigenvectors. Descriptor-output overloads and the old outer
  `DDLA_EIG_DC_LEAF` policy are removed. Multi-rank leaves use local STEDC.
- Replicated/root-gather spectral solver routes are removed. Global matrix-sized
  storage stays distributed, subject to descriptor/block and panel overhead.

### Fixes and performance work

- Collective preparation/failure agreement, transactional GPU stream replacement,
  subcommunicator device selection and asynchronous sink-counter lifetimes.
- NaN-safe zero-product handling in active GPU variable-batch GEMM paths and
  mixed batched leading-dimension overflow checks.
- Bounded QR logical panels independently of descriptor blocks; phased solver
  workspace reuse and host-staging reservation before numerical updates.
- CPU packing/thread policies, mixed GEMM layout reuse, SUMMA panel pipelining,
  and hardware-scoped eigensolver routing. These are workload-dependent changes,
  not a release-wide speedup guarantee. A small large-case CPU PSTEDC regression
  was accepted; see the [performance notes](docs/releases/0.0.7.md#performance-and-limitations).

[Published as v0.0.7](https://github.com/userchba/LibDDLA/releases/tag/v0.0.7).

## 0.0.6

Previous release baseline: tag `v0.0.6`. This changelog starts with 0.0.7;
consult Git history for earlier changes.
