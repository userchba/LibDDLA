# Singular value decomposition

[Algorithm guide](README.md) · [简体中文](../svd.md)

Let $A\in\mathbb C^{m\times n}$ and $k=\min(m,n)$. PGESVD computes the economy-size factorization $A=U\Sigma V^H$. The matrix $U$ has $k$ columns and $V^H$ has $k$ rows. Either set of vectors can be omitted.

## PGEBRD alternates column and row elimination

Start with $m\ge n$. Let $x$ be the active portion of the current column. A left reflector satisfies $H^H x=\beta e_1$, leaving the diagonal entry. After applying it, let $r$ be the active portion of that row, starting at the superdiagonal. A right reflector $G$ satisfies $rG=\eta e_1^T$, leaving the superdiagonal entry. The right reflector starts at the next column, so the current diagonal entry is preserved. Together the two steps give

$$
H^H A_{\rm active}G =
\begin{bmatrix}
  \beta & \eta e_1^T\\
  0 & A_{\rm next}
\end{bmatrix}.
$$

The next step works on the bottom-right block $A_{\rm next}$. By induction, $Q^HAP=B$, where $Q$ and $P$ are ordered products of the left and right reflectors, respectively. The active square block of $B$ is upper bidiagonal. For $m<n$, apply the right reflector first and the left reflector second to give a lower bidiagonal. For complex input, reflector generation chooses phases so that the diagonal and adjacent diagonal passed to the bidiagonal solver are real.

The panel stores both reflector sets and their $\tau$ values. Distributed left and right updates read segments on different axes. After grouping reflectors, the trailing matrix update is $C\leftarrow C-VY^H-XW^H$. Here $V,W$ hold the left and right reflectors and $X,Y$ capture the panel contributions. Each rank accumulates them into its own trailing blocks using local matrix multiplication. See the [PGEBRD panel and bidiagonal reduction](../../../src/SVD/pgebrd.cpp).

## PBDSDC merges two bidiagonal subproblems

For an upper bidiagonal, split at a middle row. Let $b^T$ be the original row at the cut and $\widehat B$ the matrix with that row set to zero. The two active rectangular blocks can be factored independently. Adding the original row back gives

$$
B=\widehat B+e_i b^T,\qquad
B^TB=\widehat B^T\widehat B+bb^T,
$$

The cross terms vanish because $\widehat B^T e_i=0$. The orthogonal basis $V_0$ formed from the right singular vectors of the child SVDs diagonalizes $\widehat B^T\widehat B$. In this basis,

$$
V_0^T B^T B V_0=D+zz^T,\qquad z=V_0^T b.
$$

The entries of $D$ are the squared child singular values and the zeros introduced by the split. The merge updates the child singular values with a coupling vector, then maps the resulting vectors through the child bases. The identity locates the coupling. The implementation uses LASD-style deflation and root finding directly for the bidiagonal singular values and merges the left and right factors in a distributed row layout. When PGESVD computes only singular values, it uses dqds with linear storage for the bidiagonal solve. See the [bidiagonal divide and conquer](../../../src/SVD/pbdsdc.cpp) and [SVD driver](../../../src/SVD/pgesvd.cpp).

## Recovering U and V from the bidiagonal factors

Factor the active $k\times k$ bidiagonal as $B_k=U_B\Sigma V_B^T$. For a tall matrix, pad $U_B$ with zero rows to form the $m\times k$ matrix $\widetilde U_B$. For a wide matrix, pad $V_B^T$ with zero columns on the right to form the $k\times n$ matrix $\widetilde V_B^H$. Then

$$
A=QBP^H=(Q\widetilde U_B)\Sigma(\widetilde V_B^H P^H).
$$

The left output therefore needs $Q$, and the right output needs $P^H$. The requested outputs determine which transformations to apply. PUNMBR uses the saved reflectors to apply them. See [PUNMBR](../../../src/SVD/punmbr.cpp).

## Starting with QR for large aspect ratios

For a tall matrix, when the QR path is enabled and the layout is eligible, first compute $A=Q_1 R$. Here $R$ is $k\times k$ and $Q_1$ has $k$ orthonormal columns. Reduce and factor just $R$. With $R=U_R\Sigma V_R^H$,

$$
A=(Q_1U_R)\Sigma V_R^H.
$$

For a wide matrix, use $A^H=Q_1 R$ to obtain $A=V_R\Sigma(Q_1U_R)^H$. This runs the one-sided QR on the large matrix and bidiagonalization on the smaller square matrix. The default path bidiagonalizes the input directly. `DDLA_SVD_SHAPE=qr` enables the QR path when the aspect ratio is at least 4 and the distributed layout is eligible. See [shape selection and execution](../../../src/SVD/pgesvd.cpp).
