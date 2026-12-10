# LibDDLA Algorithm Guide

[简体中文](../README.md)

This guide derives the dense distributed algorithms in LibDDLA (Dense Distributed Linear Algebra) from their block equations. Each chapter identifies the equation to solve at the current step, the ranks that own the data, the blocks that need to move, and the data the next step will read. CPU and GPU backends use the same public entry points. The chapters describe distributed paths, single-rank local-library paths, and any special layouts they use.

| Chapter | Questions |
| --- | --- |
| [Distributed BLAS and data movement](blas.md) | How do local products become a global result? What data do the AB, AC, and BC variants of PGEMM move? |
| [Triangular multiplication, solve, and inversion](triangular.md) | How do we solve the current block column? Why does upper-triangular inversion update to the right and lower-triangular inversion to the left? |
| [LU factorization, solve, and inversion](lu.md) | How does $PA=LU$ give the panel updates, the two triangular solves, and the final column swaps? |
| [Cholesky and LDLᵀ/LDLᴴ](cholesky-ldlt.md) | How do the positive definite, indefinite, and positive semidefinite cases select pivots and update the remaining blocks? |
| [QR, QL, LQ, RQ, and least squares](qr.md) | How does a Householder reflector eliminate entries? How do several reflectors become one block update? |
| [Eigenvalues and eigenvectors](eigen.md) | How do we reduce a dense Hermitian problem to tridiagonal form and transform the eigenvectors back? |
| [Singular value decomposition](svd.md) | How do left and right reflectors produce a bidiagonal matrix? How do we merge two subproblems? |

Each chapter covers the precisions, backends, and C++, Fortran, and Python entry points that share the same formulas. See the [API overview](../../../README.md#api-overview) for signatures and argument constraints and the [workspace documentation](../../workspace.md) for buffer interfaces and lifetimes.

## Blocks, process coordinates, and local indices

Let $A^T$ denote the transpose, $A^H=\overline{A}^{\,T}$ the conjugate transpose, and $I$ the identity. Block subscripts in the derivations refer to positions in the mathematical matrix. Process coordinates and source-code indices are zero-based. ScaLAPACK-style starting indices explicitly passed to public routines, such as `ia, ja`, are one-based.

Let the process grid be $P_r\times P_c$. The descriptor specifies the block height $m_b$, block width $n_b$, and owner $(r_0,c_0)$ of the first block. A global zero-based element $(i,j)$ has block indices

$$
I_b=\left\lfloor i/m_b\right\rfloor,\qquad
J_b=\left\lfloor j/n_b\right\rfloor.
$$

The owning process has coordinates

$$
\big((r_0+I_b)\bmod P_r,\ (c_0+J_b)\bmod P_c\big)
$$

Each rank packs its blocks in global order into a local column-major array. Local indices and `LLD` determine the element address. On a $2\times2$ grid with source $(0,0)$, the first three block rows and columns have these owners.

| Block row / block column | 0 | 1 | 2 |
| --- | --- | --- | --- |
| 0 | (0,0) | (0,1) | (0,0) |
| 1 | (1,0) | (1,1) | (1,0) |
| 2 | (0,0) | (0,1) | (0,0) |

If $A_{i0}$ is needed to update every column of its block row, it is broadcast along the **process row**. If $B_{0j}$ is needed to update every row of its block column, it is broadcast along the **process column**. A rank runs local BLAS for the output blocks it owns. For edge blocks and regions with unaligned starts, use the actual intersection dimensions.

A broadcast shares one owner's data with a group. A reduction combines distinct contributions from members of a group. MPI and NCCL/RCCL provide these operations. Block ownership determines the communication scope, and all members of the group must follow compatible call ordering and buffer lifetimes.

See [descriptor and index mapping](../../../src/ddla_desc.cpp), [communication scopes](../../../src/comm_traits.h), and the [communication implementation](../../../src/communicator.cpp).
