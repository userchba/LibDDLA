# Distributed BLAS and data movement

[Algorithm guide](README.md) · [简体中文](../blas.md)

## Matrix multiplication with PGEMM

Write the transposed or conjugate-transposed input views as $\widehat A=\operatorname{op}(A)$ and $\widehat B=\operatorname{op}(B)$. Partition along the shared dimension $K$. Each output block satisfies

$$
C_{ij}^{\rm new}=\beta C_{ij}^{\rm old}+\alpha\sum_s\widehat A_{is}\widehat B_{sj}.
$$

This sum gives three ways to organize communication.

### AB broadcasts K panels

1. Fix $s$. Broadcast $\widehat A_{is}$ along its process row and $\widehat B_{sj}$ along its process column. If an input layout or transpose misaligns its panel with the local blocks of $C$, assemble the panel from the block intersections with the target.
2. The process owning $C_{ij}$ runs local GEMM. The first panel computes $C_{ij}\leftarrow\beta C_{ij}+\alpha\widehat A_{is}\widehat B_{sj}$. Later panels accumulate with coefficient $1$.
3. Take the next group of $K$ blocks until the sum is complete. The GPU path can use two sets of panel buffers to prepare the next panel while computing with the current one. Events mark when a buffer can be reused.

For example, $C_{12}$ only depends on block row 1 of $A$ and block column 2 of $B$. With two blocks along $K$, it accumulates $A_{10}B_{02}$ and then $A_{11}B_{12}$. See [panel broadcasts and local GEMM in Summa](../../../src/PBLAS/pgemm_run.cpp).

### BC and AC reduce output panels

Partition the indices along the shared dimension into sets $K_p$ according to which process owns the stationary operand.

$$
D_{ij}^{(p)}=\sum_{s\in K_p}\widehat A_{is}\widehat B_{sj},\qquad
C_{ij}^{\rm new}=\beta C_{ij}^{\rm old}+\alpha\sum_pD_{ij}^{(p)}.
$$

- **BC** keeps $A$ stationary. Take an output-column panel of $B$, align its blocks along the shared dimension, and send them to the ranks owning the corresponding blocks of $A$. Each rank computes partial results for its $K_p$. With ordinary non-transposed layouts, reduce these partial results along the process row.
- **AC** keeps $B$ stationary. Take an output-row panel of $A$ and use the same decomposition to compute local partial sums. With ordinary non-transposed layouts, reduce along the process column.
- Write the reduction result to the target layout of $C$ and apply $\beta$ once per output panel. Transposition can change which process-grid axis corresponds to the shared dimension.

The loop broadcasts an input panel, runs local GEMM, reduces the partial sums, and writes the output panel. The selector uses matrix dimensions, layouts, transpositions, and communication cost. For nontransposed long contractions, $k\ge 8\max(m,n)$, it takes the branch with the smallest logical payload, since both inputs then dwarf $C$. See the [execution phases](../../../src/PBLAS/pgemm_run.cpp) and [algorithm selection](../../../src/PBLAS/pgemm_select.cpp).

## Vector and matrix-vector operations

Partition a distributed vector into segments along the descriptor's rows or columns. When two vectors have different partitions, first intersect their segments in logical index space. For a dot product, accumulate $s_p=\sum_{i\in J_p} x_i^\star y_i$ over each intersection $J_p$, then reduce $\sum_p s_p$. DOTU uses $x_i^\star=x_i$, and DOTC uses $x_i^\star=\overline{x_i}$. Swap, copy, AXPY, and rotations also align the operands by logical index.

NRM2 tracks $(s,q)$ for each segment, representing the sum of squares $s^2q$. To merge two segments, take $s=\max(s_a,s_b)>0$, compute $q=(s_a/s)^2q_a+(s_b/s)^2q_b$, and return $s\sqrt q$ after reduction. An all-zero segment gives zero. ASUM and IAMAX measure complex elements by $|\Re x_i|+|\Im x_i|$. Ties for the maximum go to the earliest logical element. See the [vector routines](../../../src/PBLAS/pblas_level1.cpp) and [NRM2](../../../src/PBLAS/pnrm2.cpp).

For output block $i$ of GEMV, each local matrix block contributes $z_{ij}=\widehat A_{ij}x_j$. Send $x_j$ to the rank that computes this term, then sum the $z_{ij}$ contributions for each output segment to obtain $y_i\leftarrow\beta y_i+\alpha\sum_jz_{ij}$. SYMV and HEMV reconstruct blocks across the stored triangle with $A_{ji}=A_{ij}^T$ and $A_{ji}=A_{ij}^H$, respectively. Each block of GER needs only its two vector segments to update $A_{ij}\leftarrow A_{ij}+\alpha x_i y_j^\star$.

Restricting the outer product to the stored triangle gives the SYR/HER rank-one update. SYR2/HER2 add a term with the two vectors exchanged. For HER2, the update is $\alpha xy^H+\overline\alpha yx^H$, whose paired coefficients keep it Hermitian. The local banded and packed routines use the same row and column relations to find the active entries. See the [triangular routines](triangular.md) for TRMV and TRSV dependencies, [distributed GEMV](../../../src/PBLAS/level2/pgemv_run.cpp), and the [Level 2 interfaces](../../../README.md#level-2-blas-and-pblas).

## Symmetric, Hermitian, and diagonal structure

For each output block $(i,j)$ of SYRK/HERK, accumulate $\widehat A_{is}\widehat A_{js}^T$ or $\widehat A_{is}\widehat A_{js}^H$ over the $K$ panels. HER2K accumulates two terms in each output block.

$$
C\leftarrow\beta C+\alpha\widehat A\widehat B^H+
\overline\alpha\widehat B\widehat A^H.
$$

These routines update the selected triangle. SYR2K uses transposes and coefficient $\alpha$ for both products. SYMM/HEMM obtain the panels they need by transposing or conjugate-transposing the stored triangle and then accumulate along the shared dimension. Triangle-output GEMM uses the same product formula with writes limited to the selected triangle. See the [shared rank-update implementation](../../../src/PBLAS/prankk_impl.cpp).

For PDGMM, left diagonal scaling gives $C_{ij}=x_iA_{ij}$ and right diagonal scaling gives $C_{ij}=A_{ij}x_j$. Each rank has the full diagonal vector $x$ and uses global row or column indices to select entries for its local output. With PDAM, each diagonal entry owner applies $A_{ii}\leftarrow A_{ii}+\alpha$. PDIAG_LOGDET reduces $\log |a_{ii}|$ and the phase over the diagonal, then wraps the phase into the principal interval $(-\pi,\pi]$. This computes the logarithm without forming the diagonal product. See [PDGMM](../../../src/PBLAS/pdgmm.cpp) and [PDIAG_LOGDET](../../../src/PBLAS/pdiag_logdet.cpp).

## Scaling, transpose, redistribution, and batched GEMM

PGEADD computes $C_{ij}\leftarrow\alpha\operatorname{op}(A)_{ij}+\beta\operatorname{op}(B)_{ij}$ on the target region. For each active input, map the target interval back to the corresponding source rows and columns and exchange the intersections of the source and destination blocks. A rank can work locally when it owns both ends. PGEMR2D moves the values at corresponding positions. Gather collects the intersections at a designated rank, and scatter sends them from that rank back to the owners. Matrix completion copies or conjugates the stored triangle according to the ownership of the opposite triangle. Hermitian completion also takes the real parts of diagonal entries. See [PGEADD](../../../src/PBLAS/pgeadd.cpp), [PGEMR2D](../../../src/PBLAS/pgemr2d.cpp), and [matrix completion](../../../src/Eigensolver/pherm_complete.cpp).

Single-rank mixed-domain GEMM follows $AZ=A\Re Z+iA\Im Z$ or $ZA=\Re Z\,A+i\Im Z\,A$, where $A$ is real. Each input retains its $\operatorname{op}$ and each output uses its $\alpha,\beta$ coefficients. Variable-size batched GEMM applies the GEMM formula independently to each entry. The two-stage interface computes an intermediate $C_0$ within a segment and then uses $C_0$ as the left or right input of the second multiplication. Later segments can reuse those storage addresses after both stages of the current segment finish. See the [mixed-domain implementation](../../../src/BLAS/gemm_mixed.cpp) and [batched interfaces](../../../include/ddla/ddla.h).
