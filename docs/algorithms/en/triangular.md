# Triangular multiplication, solve, and inversion

[Algorithm guide](README.md) · [简体中文](../triangular.md)

Let $T$ be triangular and $S=\operatorname{op}(T)$ be the coefficient matrix. The `trans` argument selects the original matrix, transpose, or conjugate transpose. Transposition switches the effective triangle. Unit-diagonal mode treats diagonal entries as ones.

## Triangular multiplication

`ptrmm` computes $B\leftarrow\alpha SB$ or $B\leftarrow\alpha BS$. For left multiplication by an upper-triangular matrix, the block row is

$$
(B_{\rm new})_{i,:}=\alpha\sum_{k\ge i}S_{ik}(B_{\rm old})_{k,:}.
$$

The term involving $S_{ii}$ is a local triangular product. The other terms are general matrix products. Each step uses blocks in the effective triangle. Because the operation overwrites $B$, any part of $B_{\rm old}$ needed by a later step must be read before it is overwritten.

`ptrtrm` computes $C\leftarrow\alpha\operatorname{op}(A)\operatorname{op}(B)+\beta C$ with a separate triangle flag for each input. The block sum includes only values of $k$ where both inputs contribute. For upper times upper, $i\le k\le j$. For upper times lower, $k\ge\max(i,j)$. Matching effective triangles update the corresponding triangle of $C$. Opposite effective triangles can produce a full output.

See [PTRMM](../../../src/PBLAS/ptrmm.cpp) and [PTRTRM](../../../src/PBLAS/ptrtrm.cpp).

## Triangular solve

For the left-side equation $SX=B$, start with the lower-triangular case and partition at the current diagonal block.

$$
\begin{bmatrix}S_{11}&0\\S_{21}&S_{22}\end{bmatrix}
\begin{bmatrix}X_1\\X_2\end{bmatrix}
=
\begin{bmatrix}B_1\\B_2\end{bmatrix}.
$$

The first row gives $S_{11}X_1=B_1$. Once a local TRSM on the diagonal block gives $X_1$, the second row becomes $S_{22}X_2=B_2-S_{21}X_1$. Broadcast the solved $X_1$ and the relevant $S_{21}$, then update the pending right-hand side in place with GEMM. A left-side solve therefore proceeds top to bottom for a lower triangle and bottom to top for an upper triangle.

For the right-side equation $XS=B$, partition by columns. With an effective upper triangle, solve $X_1S_{11}=B_1$, then $X_2S_{22}=B_2-X_1S_{12}$. A right-side solve proceeds left to right for an upper triangle and right to left for a lower triangle. Both sides use the same sequence of local TRSM, broadcast, and update of the pending right-hand side.

See [PTRTRS](../../../src/PBLAS/ptrtrs.cpp).

## Upper triangular inversion

For an upper triangle, `ptrtri` solves $XU=I$. Write the equation with three block columns.

$$
\begin{bmatrix}
X_{11}&X_{12}&X_{13}\\
0&X_{22}&X_{23}\\
0&0&X_{33}
\end{bmatrix}
\begin{bmatrix}
U_{11}&U_{12}&U_{13}\\
0&U_{22}&U_{23}\\
0&0&U_{33}
\end{bmatrix}
=I.
$$

Compare the terms in block column $j$. The diagonal block gives $X_{jj}U_{jj}=I$. For $i<j$,

$$
X_{ij}U_{jj}
=-\sum_{k=i}^{j-1}X_{ik}U_{kj}.
$$

This sum is the right-hand side for the current block column. Accumulating it when column $j$ is reached would require gathering contributions from previously solved columns of $X$. LibDDLA sends each contribution to the right as soon as its column $k$ is solved.

1. At the start of step $k$, completed columns already contain $X$. The part of the current column above the diagonal holds the pending right-hand side. Solve it with a right-side TRSM using the **original** $U_{kk}$. The owner of the diagonal block inverts it locally.
2. Save the original blocks $U_{kj}$ before overwriting them. Broadcast the saved block row and the completed block column $X_{:,k}$.
3. For $j>k$, the current block row receives its first contribution. Use TRMM to write $R_{kj}=-X_{kk}U_{kj}$. Earlier block rows already contain partial sums. Use GEMM to accumulate $R_{ij}\leftarrow R_{ij}-X_{ik}U_{kj}$ for $i<k$.
4. By the time the algorithm reaches column $j$, $R_{ij}$ contains every term in the sum. A right-side TRSM with the original diagonal block produces the final $X_{ij}$.

The first step completes column 1. The second reads $R_{12}$ from column 2 to obtain $X_{12}$, then uses block row 2 to update column 3. The stored matrix after the first and second steps is shown below.

$$
\begin{bmatrix}
X_{11} & R_{12} & R_{13}^{(1)}\\
       & U_{22} & U_{23}\\
       &        & U_{33}
\end{bmatrix}
\quad\longrightarrow\quad
\begin{bmatrix}
X_{11} & X_{12} & R_{13}^{(2)}\\
       & X_{22} & R_{23}\\
       &        & U_{33}
\end{bmatrix}.
$$

Take $U=\begin{bmatrix}2&1&3\\0&4&2\\0&0&5\end{bmatrix}$ with block width 1. Step 1 gives $X_{11}=1/2$ and writes $R_{12}=-1/2$ and $R_{13}=-3/2$. Step 2 gives $X_{12}=R_{12}/4=-1/8$ and $X_{22}=1/4$. It then updates $R_{13}$ to $-3/2-(-1/8)\cdot2=-5/4$ and writes $R_{23}=-(1/4)\cdot2=-1/2$. The final step divides by 5, giving $X_{13}=-1/4$ and $X_{23}=-1/10$, with $X_{33}=1/5$ on the diagonal.

In the block derivation, each $R_{ij}$ with $i<j$ receives $j-i$ contributions and is then solved once. Each write adds a new $k$ term. For example, $R_{13}$ receives two contributions, and $R_{14}$ receives three.

## Lower triangular inversion

For a lower triangle, solve $XL=I$. For $i>j$,

$$
X_{ij}L_{jj}=-\sum_{k=j+1}^{i}X_{ik}L_{kj}.
$$

Column $j$ depends on the solved columns to its right. Walk from right to left, accumulating contributions to the left as each column is completed. The pending right-hand side is stored below the diagonal, and the update mirrors the upper-triangular case.

In the implementation, `finish_column` and `update_pending_columns` serve both traversal directions. The solved block column is shared along process rows and the original block row along process columns. Pending columns can be batched in the temporary buffer. With one process column, local GEMM can read the already solved block column directly from the matrix. The distributed non-unit-diagonal path first scans for zero diagonal entries. Unit-diagonal mode ignores and preserves the stored diagonal. The strict opposite triangle and leading-dimension padding are preserved. A single rank uses local TRTRI.

See [PTRTRI](../../../src/PBLAS/ptrtri.cpp). [LU inversion](lu.md#lu-inversion) and [Cholesky inversion](cholesky-ldlt.md#cholesky-inversion) both use triangular inversion.
