# Cholesky and LDLᵀ/LDLᴴ

[Algorithm guide](README.md) · [简体中文](../cholesky-ldlt.md)

## Standard Cholesky

For a Hermitian positive definite matrix, seek a lower-triangular factor $L$ with $A=LL^H$. The block product is

$$
\begin{bmatrix}A_{11}&A_{21}^H\\ A_{21}&A_{22}\end{bmatrix}
=
\begin{bmatrix}L_{11}&0\\L_{21}&L_{22}\end{bmatrix}
\begin{bmatrix}L_{11}^H&L_{21}^H\\0&L_{22}^H\end{bmatrix}.
$$

1. The diagonal block gives $A_{11}=L_{11}L_{11}^H$. Its owning rank calls local POTRF.
2. The lower-left equation is $A_{21}=L_{21}L_{11}^H$. Send $L_{11}$ to the ranks holding the current block column and solve for $L_{21}$ with a right-side TRSM.
3. The bottom-right equation gives the next positive definite trailing matrix $A_{22}-L_{21}L_{21}^H$. The distributed implementation prepares the block column and its adjoint layout. Each rank updates the blocks it owns in the selected triangle. Diagonal blocks use HERK, and off-diagonal blocks use GEMM or batched GEMM.

The upper-triangular factor satisfies $A=U^HU$. Solve for $U_{12}$ with a left-side TRSM and subtract $U_{12}^HU_{12}$ from the trailing matrix. `ppotrs` uses the factor to solve two triangular systems. For example, the lower-triangular factor gives the left-side solves $LY=B$ and then $L^H X=Y$. For a right-side system, remove the factors from right to left in the product. `pposv` combines factorization and solve and reports the corresponding `INFO` if factorization finds a nonpositive pivot.

See [PPOTRF](../../../src/Cholesky/ppotrf.cpp), [PPOTRS](../../../src/Cholesky/ppotrs.cpp), and [PPOSV](../../../src/Cholesky/pposv.cpp).

## Bottom-right Cholesky

`ppotrf_bottom_right` works from the last diagonal block toward the top left. For the upper triangle, this entry point uses $A=UU^H$. Partition at the current bottom-right block.

$$
\begin{bmatrix}A_{11}&A_{12}\\A_{12}^H&A_{22}\end{bmatrix}
=
\begin{bmatrix}U_{11}&U_{12}\\0&U_{22}\end{bmatrix}
\begin{bmatrix}U_{11}^H&0\\U_{12}^H&U_{22}^H\end{bmatrix}.
$$

First factor $A_{22}=U_{22}U_{22}^H$ and then solve $U_{12}U_{22}^H=A_{12}$. Update the top-left block as $A_{11}\leftarrow A_{11}-U_{12}U_{12}^H$. Lower-triangular mode uses $A=L^HL$ and updates in the same direction. This routine requires a square process grid and square descriptor blocks. The preceding section gives the factorization conventions for standard `ppotrf`.

See [PPOTRF_BOTTOM_RIGHT](../../../src/Cholesky/ppotrf_bottom_right.cpp).

## Cholesky inversion

For $A=LL^H$, [PTRTRI](triangular.md#lower-triangular-inversion) gives $X=L^{-1}$, followed by $A^{-1}=X^H X$. For $A=U^HU$, first obtain $X=U^{-1}$ and then compute $A^{-1}=XX^H$.

For the upper triangle, the product for output block $(i,j)$ with $i\le j$ is

$$
(XX^H)_{ij}=\sum_{k\ge j} X_{ik}X_{jk}^H.
$$

The term with $k=j$ includes a triangular diagonal block. Local triangular multiplication handles this term, and LAUUM/HERK handles the squared products on the output diagonal. Ranks owning different values of $k$ can compute the remaining rectangular contributions locally and reduce them to the output block owner. For the lower triangle, expand $X^H X$ in the corresponding way. The computation writes the selected triangle.

See [PPOTRI](../../../src/Cholesky/ppotri.cpp).

## Truncated pivoted Cholesky for positive semidefinite matrices

`ppstrf` builds a low-rank factor one column at a time. After $k$ steps, let $L_k$ be the factor so far and $R=A-L_kL_k^H$ the residual matrix. The implementation tracks its diagonal $d_i=R_{ii}$ and generates each column in three steps.

1. Find the largest $d_p$ among unselected positions by reduction and compute the residual trace $\sum_i d_i$. Stop when the trace reaches the tolerance or the factor reaches the rank limit.
2. Read the selected column of the original matrix and form the residual column $r=A_{:,p}-L_k(L_k)_{p,:}^H$.
3. Set $\ell=r/\sqrt{d_p}$ and update $d_i\leftarrow d_i-|\ell_i|^2$. Zero the entries at previously selected positions in the new column. Append the column to $L_k$.

The output $L$ is distributed in contiguous slabs in original row order. `piv` records the selected one-based original indices in pivot order. The input $A$ is preserved. Each step uses an original column, the existing factor, and the diagonal vector to compute the update.

See [PPSTRF](../../../src/Cholesky/ppstrf.cpp).

## LDLᵀ / LDLᴴ for indefinite matrices

Use the mathematical convention $PAP^T=LDL^H$ for a Hermitian matrix. For a symmetric matrix, replace $H$ by $T$. The diagonal of $L$ is one and each diagonal block of $D$ can be $1\times1$ or $2\times2$. With $D_{11}$ as the current pivot block, the block product gives

$$
A_{21}=L_{21}D_{11},\qquad
A_{22}^{(\mathrm{next})}=A_{22}-L_{21}D_{11}L_{21}^H.
$$

1. The pivoted path uses the Bunch–Kaufman criterion to compare diagonal and off-diagonal magnitudes in the current column and candidate row. It selects a scalar or a $2\times2$ pivot block and applies symmetric row and column swaps.
2. Solve with $D_{11}$ to obtain the multipliers $L_{21}$. Set $W=L_{21}D_{11}$ so that the trailing update is $A_{22}-WL_{21}^H$. The panel buffers hold the columns needed for the update.
3. The solve first permutes the right-hand side, then solves with $L$, $D$, and $L^H$ in sequence, and finally undoes the permutation. A scalar block of $D$ uses reciprocal scaling. A $2\times2$ block solves for both rows using the pair of right-hand sides before either is overwritten.

The off-diagonal entries of the $2\times2$ blocks in $D$ share matrix storage with the multipliers. The implementation uses LAPACK-style pivot records to interpret the swaps and $2\times2$ blocks. The unpivoted variant uses scalar diagonal blocks and the same Schur complement update. An upper-triangular input traverses in reverse.

See the distributed implementations of [P(H/S)ETRF](../../../src/LDLT/phetrf.cpp) and [P(H/S)ETRS](../../../src/LDLT/phetrs.cpp), and the [PSYTRF entry point](../../../src/LDLT/psytrf.cpp).
