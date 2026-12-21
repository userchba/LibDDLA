# LibDDLA 0.0.8 performance report

At **536 × 536 with 32 matrices and 154 requested eigenvectors**, the HIP
real solver took **81.6 ms** per batch, down from 149.2 ms. The complex
solver took **157.7 ms**, down from 212.3 ms. The corresponding speedups
on a V100 were **1.10×** and **1.08×**.

Two comparisons answer different upgrade questions.

| Workload | Baseline | Candidate | Hardware |
| --- | --- | --- | --- |
| [Batched eigensolvers](#batched-eigensolvers) | [9ab0c45](https://github.com/userchba/LibDDLA/commit/9ab0c457262cd5096a000367b58cffa71675948b), before [PR #47](https://github.com/userchba/LibDDLA/pull/47) | [5aedfae](https://github.com/userchba/LibDDLA/commit/5aedfae5d821806be15bb8cb2abb6e9822071bc0) | One Hygon gfx906 DCU or one NVIDIA V100 |
| [Distributed operations](#distributed-operations) | [v0.0.7](https://github.com/userchba/LibDDLA/releases/tag/v0.0.7) | [528c7c1](https://github.com/userchba/LibDDLA/commit/528c7c10071819c3abc81894780be6aca14f6dea) with the 0.0.8 version header | Four gfx906 DCUs on one node |

The batch APIs first ship in 0.0.8. The batched timings compare two
development snapshots that both implement these APIs.
The distributed comparison covers operations available in both releases.

## Batched eigensolvers

Each call returns all `n` eigenvalues and the first `nev` eigenvectors of
each matrix. The sweep holds the batch count at 32 and the vector fraction
at one quarter. Speedup is baseline time divided by candidate time.
Each size has equal weight in the geometric mean.

| Device and backend | Real FP64 · `syevdBatched` | Complex FP64 · `heevdBatched` |
| --- | ---: | ---: |
| gfx906 · HIP | 1.372× | 1.162× |
| V100 · CUDA | 1.183× | 1.140× |

![Speedup and modeled FP64 rate by matrix order for real and complex batches on gfx906 and V100](batched.png)

For these batch sizes, the [automatic algorithm](../../performance.md)
uses one stage up to order 512 and two stages at the sampled orders
640–1024. On gfx906, real speedup falls from 1.74× at 512 to 1.14× at
640, even as the modeled fraction of peak rises. **Use elapsed time to
choose a solver for a fixed input.** Increasing the order can raise the
modeled rate while taking longer to solve the batch.

### Partial eigenvectors at order 536

These extra cases use `nev=154` and are excluded from the sweep above.
The candidate selects one stage for these two HIP batch sizes. The
baseline on HIP and both CUDA builds select two stages. Times are
milliseconds per batch. Percentages use the candidate time.

| Backend | Type | Batch | Baseline ms | Candidate ms | Speedup | % nominal FP64 | % measured DGEMM |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| HIP | Real | 32 | 149.245 | 81.586 | 1.829× | 2.31 | 3.15 |
| HIP | Complex | 32 | 212.267 | 157.735 | 1.346× | 4.79 | 6.51 |
| HIP | Real | 64 | 181.206 | 114.099 | 1.588× | 3.31 | 4.50 |
| HIP | Complex | 64 | 300.488 | 244.335 | 1.230× | 6.18 | 8.41 |
| CUDA | Real | 32 | 75.441 | 68.639 | 1.099× | 2.44 | 2.47 |
| CUDA | Complex | 32 | 107.514 | 99.281 | 1.083× | 6.76 | 6.83 |
| CUDA | Real | 64 | 108.216 | 98.341 | 1.100× | 3.41 | 3.45 |
| CUDA | Complex | 64 | 157.370 | 147.204 | 1.069× | 9.12 | 9.22 |

### How to read the rates

We use the [earlier benchmark convention](https://github.com/userchba/LibDDLA/pull/47)
of `batch × n³ × 8/3` real operations for the symmetric solver and
`batch × n³ × 32/3` for the Hermitian solver. Divide by elapsed seconds to
obtain a modeled rate. This convention assigns the same work to every
`nev`. It cannot measure instruction counts, hardware occupancy or how
much work the partial back-transform saved.

| Device | FP64 model | Nominal TFLOP/s | Resident DGEMM TFLOP/s at orders 2048 / 4096 / 6144 |
| --- | --- | ---: | --- |
| gfx906 | 64 CUs × 32 lanes × 2 FLOP × 1.70 GHz | 6.9632 | 4.443 / 4.692 / **5.117** |
| V100-SXM2 32 GB | 80 SMs × 32 lanes × 2 FLOP × 1.53 GHz | 7.8336 | 5.870 / 6.499 / **7.746** |

The nominal model uses the device-reported clock. DGEMM used device events
on the handle stream with resident FP64 operands, one warm-up and five
timed calls at each order. The best of the three medians is the reference
for both scalar types. The eigensolver times include host dispatch and
synchronization, unlike the device-event reference.

### Accuracy and repeatability

The [driver](batched.cpp) generates a deterministic real symmetric or
complex Hermitian matrix per order with `mt19937` seeded by `n`. Matrix
`i` adds `0.01 × (i+1)` to the diagonal. For each solve we checked every
per-matrix status. On the last solve of each round we checked sorted
eigenvalues against a shifted CPU LAPACK reference and checked every
returned vector. The table gives maxima over the two candidate rounds
and all ten shapes for each type.

| Backend | Type | Eigenvalue error | Column residual | Orthogonality error |
| --- | --- | ---: | ---: | ---: |
| HIP | Real | 1.533e-14 | 4.205e-15 | 7.105e-15 |
| HIP | Complex | 1.485e-14 | 5.160e-15 | 1.665e-14 |
| CUDA | Real | 1.207e-14 | 4.335e-15 | 7.550e-15 |
| CUDA | Complex | 1.355e-14 | 5.673e-15 | 1.577e-14 |

The eigenvalue error is the largest absolute difference divided by
`S = max(abs(λ_reference)) + 0.01 × batch`, using the unshifted spectrum.
The residual is the largest `‖Az − λz‖₂ / S` over individual columns.
Orthogonality is the largest entry magnitude in `ZᴴZ − I`. Both revisions
passed the finite-value and 1e-10 error checks.

For each platform, both libraries ran on the same device in order
**baseline, candidate, candidate, baseline**. Each round used a fresh
process. Each shape had one warm-up and five timed calls. The timer
started after restoring and synchronizing the input and stopped after
solver synchronization. We averaged the two round medians per revision.
Across all 40 matched cases, both candidate medians were below both
baseline medians. These runs sample one allocation per platform.

## Distributed operations

Four Hygon DCUs used a 2 × 2 process grid, 128 × 128 blocks, RCCL and seven
CPU cores per rank. The timer includes synchronization and takes the
maximum elapsed time across ranks. A negative change means less time.

| FP64 operation | Dimensions | v0.0.7 ms | Candidate ms | Time change |
| --- | --- | ---: | ---: | ---: |
| `pgemm` NN | 1024 × 1024, k = 32768 | 69.765 | 41.455 | −40.58% |
| `pgemm` NN | 4096 × 4096, k = 4096 | 25.802 | 25.721 | −0.32% |
| `pgeadd` TN | 4096 × 4096 | 6.902 | 6.828 | −1.06% |
| `ppotrf` lower | 2048 × 2048 | 18.184 | 18.394 | +1.15% |
| `ppotrf` lower | 4096 × 4096 | 41.792 | 42.196 | +0.96% |
| `pheevd` values only | 1024 × 1024 | 228.985 | 171.208 | −25.23% |

The clearest gain was for the long inner dimension. Square GEMM changed
little. Both Cholesky sizes took slightly longer in the extended run.
The two baseline eigensolver medians ranged from 209.84 to 248.13 ms,
so the size of that gain is less certain.

The initial run used the same four-round order and sample counts as the
batch benchmark. Cholesky was repeated with 15 timed calls per round in
reverse revision order. The table uses the longer run. The
[round medians](distributed.csv) also include the initial 2048 result.

With zero-based indices the first operand was `A(i,j) = 1/n + [i=j] × (1+i/n)`.
The second operand was all ones. Elementwise checks gave zero maximum
error for both matrix operations and at most 4.441e-16 for the lower
Cholesky factor. The eigenvalue check covered finiteness, ordering, trace
and sum of squares, with at most 1.11e-15 relative error in the moments.
It did not validate individual eigenvectors.

## Application checks and limits

- LibRI passed 18 contraction labels with zero residual. Selected LibGDLA
  tests passed for matrix operations, contractions, periodic χ₀ and GW.
- A rebuilt LibRPA hBN 6 × 6 × 1 supercell G₀W₀ run returned 1,584 finite
  quasiparticle energies. The first 216 matched the reference at printed
  precision. The largest difference over all bands was 0.01 meV.
- An existing ABACUS executable loaded the candidate library for one
  Mo₂C HSE update with the LibGDLA GPU backend. Total energy differed
  from the reference by 2.29e-9 eV.

These are compatibility checks. No application speedup is inferred.
The [known DTK QR/QL limitation](../../hip-dtk.md#native-qrql-at-extreme-finite-scales)
on extreme finite inputs reproduced on both versions. See
[PR #48](https://github.com/userchba/LibDDLA/pull/48) for test scope,
including the failed and repeated checks.

## Reproduce the results

Run `python3 plot.py` from this directory with Python 3.9+ and Matplotlib
3.6+. It reads [all 800 batch timings](batched.csv) and
[distributed round medians](distributed.csv), checks the matched pairs,
prints the tables and regenerates the chart. In the CSV, D means real
FP64 and Z means complex FP64.

For a new batch measurement, build each revision in Release mode with
CCL and OpenBLAS 0.3.29. Use one MPI rank and one visible accelerator.
The HIP build used DTK 25.04.3, HPC-X 2.13.1 and seven CPU cores. The
CUDA build used CUDA 11.8, GCC 11.3, Open MPI 4.1.8 and three CPU cores.
See the [installation instructions](../../install.md) for backend flags.

Set `SRC` and `BUILD` to the candidate source and build directories.
Set `BASE` and `RC` to the directories containing each `libddla.so`.
Use the same MPI compiler and device runtime as the library build.

```sh
mpicxx -O3 -std=c++17 -I"$SRC/include" -I"$BUILD/include" batched.cpp -L"$RC" -lddla -o sweep
export DDLA_EVD_ALGO=auto
unset DDLA_EVD_PROFILE
export OMP_NUM_THREADS=7 OPENBLAS_NUM_THREADS=7  # use 3 on V100
runtime_path=${LD_LIBRARY_PATH:-}
round=0
for lib in "$BASE" "$RC" "$RC" "$BASE"; do
  round=$((round + 1))
  export LD_LIBRARY_PATH="$lib${runtime_path:+:$runtime_path}"
  ldd ./sweep | grep libddla
  mpirun -np 1 --bind-to none ./sweep > "round-$round.csv"
done
```

Each driver row starts at the `type` field of `batched.csv`. Prepend the
platform, round number and revision to combine runs. Keep a separate
dataset when changing the hardware, revisions or workload.
