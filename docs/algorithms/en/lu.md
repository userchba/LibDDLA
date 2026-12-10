# LU factorization, solve, and inversion

[Algorithm guide](README.md) · [简体中文](../lu.md)

Let $P$ collect the row interchanges made during factorization and act on the left of $A$. Pivoted LU then satisfies

$$
PA=LU.
$$

The diagonal of $L$ is implicitly one. The diagonal of $U$ is stored explicitly. The strict lower triangle typically stores $L$ and the diagonal and upper triangle store $U$. The factorization, solve, and inverse use the same permutation convention.

## From column elimination to a block update

At elimination step $k$, select a pivot from the active part of the current column and interchange rows. Let $u_{kk}$ be the pivot after swapping. Eliminating the entries below it gives

$$
\ell_{ik}=a_{ik}/u_{kk},\qquad
a_{ij}\leftarrow a_{ij}-\ell_{ik}a_{kj}\quad(i,j>k).
$$

Save the multipliers by column and apply a rank-one update. In the code, reciprocal scaling (RSCL) performs the division, followed by the rank-one update. Grouping consecutive columns into a panel allows several rank-one updates of the trailing matrix to be combined into GEMM.

Let $\widetilde A$ denote the active blocks after the interchanges for this step. Expanding the block factorization gives

$$
\begin{bmatrix}
\widetilde A_{11}&\widetilde A_{12}\\
\widetilde A_{21}&\widetilde A_{22}
\end{bmatrix}
=
\begin{bmatrix}L_{11}&0\\L_{21}&I\end{bmatrix}
\begin{bmatrix}U_{11}&U_{12}\\0&A_{22}^{(\mathrm{next})}\end{bmatrix}.
$$

1. Factor the current panel to find $L_{11},L_{21}$, and $U_{11}$. Apply the panel's row interchanges to the other columns, including the ones holding earlier $L$ multipliers.
2. Solve $L_{11}U_{12}=\widetilde A_{12}$ to find the next block row of $U$.
3. The bottom-right equation gives $A_{22}^{(\mathrm{next})}=\widetilde A_{22}-L_{21}U_{12}$. Broadcast the block column of $L$ and the block row of $U$. Each rank runs local GEMM on the trailing blocks it owns.

`pgetrf` searches all active rows of the panel for partial pivots. The default `inplace` path eliminates entries on the distributed panel. The `gather` path sends the current window to one rank for factorization and scatters the results. The C++ `DistributedLu` implementation factors the panel, applies interchanges, broadcasts $L$, solves for $U$, broadcasts $U$, and updates the trailing matrix. Standard `IPIV` records one-based global row indices, distributed by process row and replicated across process columns. For complex pivots, BLAS AMAX compares $|\Re z|+|\Im z|$.

If factorization reports a positive `INFO`, it returns immediately with the failure index. Written entries may contain a partial result, and the remaining pivots may be unwritten. A factorization with `INFO=0` supplies the factors and pivots for downstream routines.

See [PGETRF](../../../src/LU/pgetrf.cpp), [PGETF2](../../../src/LU/pgetf2.cpp), and the [gather panel](../../../src/LU/lu_panel.cpp).

## Block pivoting and no pivoting

`pgetrf_bpiv` searches for pivots within the rows of the current diagonal block. Its owner can factor $P_1A_{11}=L_{11}U_{11}$ locally and apply the same row swaps to the rest of that block row. The factorization covers the diagonal block, so the rows below it require a separate solve for $L_{21}$.

$$
L_{11}U_{12}=P_1A_{12},\qquad
L_{21}U_{11}=A_{21},\qquad
A_{22}^{(\mathrm{next})}=A_{22}-L_{21}U_{12}.
$$

The two TRSM calls solve for the block row to the right and the block column below the diagonal. `pgetrs_bpiv` and `pgetri_bpiv` use block-relative pivot indices. Standard partial pivoting uses global row indices. `pgetrf_nopiv` follows the same block loop with $P_1=I$ and uses local unpivoted LU on the diagonal block. Compare the three variants with their respective pivot conventions and input requirements in mind.

See [PGETRF_BPIV](../../../src/LU/pgetrf_bpiv.cpp) and [PGETRF_NOPIV](../../../src/LU/pgetrf_nopiv.cpp).

## LU solve

From $PA=LU$, we have $A=P^T LU$. For $AX=B$, multiply on the left by $P$. Interchange the rows of $B$ to form $PB$, then solve in sequence.

$$
LY=PB,\qquad UX=Y.
$$

The right-side system $XA=B$ gives $(XP^T)LU=B$. First solve $YU=B$ on the right, then solve $ZL=Y$, and finally set $X=ZP$. Let $\star$ denote transpose or conjugate transpose.

| System | Equations or transformations in execution order |
| --- | --- |
| $AX=B$ | $LY=PB$, $UX=Y$ |
| $XA=B$ | $YU=B$, $ZL=Y$, $X=ZP$ |
| $A^\star X=B$ | $U^\star Y=B$, $L^\star Z=Y$, $X=P^TZ$ |
| $XA^\star=B$ | $YL^\star=BP^T$, $XU^\star=Y$ |

`pgetrs` uses existing factors. `pgesv` factors the matrix and proceeds to the solve on success. The pivot permutation is applied by `plapiv` or the corresponding block swap implementation. [PTRTRS](triangular.md#triangular-solve) solves the triangular systems.

See [PGETRS](../../../src/LU/pgetrs.cpp), [PGETRS_BPIV](../../../src/LU/pgetrs_bpiv.cpp), [PGESV](../../../src/LU/pgesv.cpp), and [PLAPIV](../../../src/PBLAS/plapiv.cpp).

## LU inversion

Taking the inverse of the factors in $PA=LU$ gives

$$
A^{-1}=U^{-1}L^{-1}P.
$$

First use [PTRTRI](triangular.md#upper-triangular-inversion) to replace $U$ with $B=U^{-1}$ in place. The strict lower triangle still holds $L$. The remaining solve is $XL=B$. Let $R$ represent the columns to the right of block column $j$. Since $L$ is lower triangular,

$$
X_j L_{jj}=B_j-X_RL_{Rj}.
$$

1. Work from right to left. Save the entries of the strict lower triangle that the current step still needs, then form the right-hand side $B_j$ in the same column region. The mathematical values of $U^{-1}$ in the strict lower triangle are zero.
2. Use the solved $X_R$ in GEMM to subtract $X_R L_{Rj}$. The distributed implementation computes partial products in column strips, redistributing and reducing them as needed.
3. Solve on the right with the unit lower-triangular block $L_{jj}$ and write the result back to the current column. After the leftmost column, the matrix holds $X=U^{-1}L^{-1}$.
4. Multiply by $P$ from the right. If the factorization applied swaps in order $S_1,S_2,\ldots,S_m$, then $P=S_m\cdots S_2S_1$. Right multiplication applies the **column swaps** in order $S_m,\ldots,S_1$, as in `apply_backward_column_swaps`.

The C++ `LuInverse` implementation runs `invert_upper_factor`, `solve_with_lower_factor`, and `apply_backward_column_swaps`. The lower-factor solve uses scratch for the current strip and its updates. It does not materialize $L^{-1}$ as a separate matrix. Use `PGETRS` to solve a system directly from a successful factorization.

See [PGETRI](../../../src/LU/pgetri.cpp), [PGETRI_BPIV](../../../src/LU/pgetri_bpiv.cpp), and [PGETRI_NOPIV](../../../src/LU/pgetri_nopiv.cpp).
