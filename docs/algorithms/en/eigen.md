# Eigenvalues and eigenvectors

[Algorithm guide](README.md) · [简体中文](../eigen.md)

## Reducing a Hermitian matrix to tridiagonal form

Let $A=A^H$ and seek $AX=X\Lambda$. If a unitary matrix $Q$ makes $T=Q^HAQ$ real symmetric tridiagonal, substitution of $X=QZ$ gives $TZ=Z\Lambda$. First reduce the matrix, then solve the tridiagonal problem, then compute $X=QZ$ when eigenvectors are requested.

### One-stage P(H/S)ETRD

Work leftward from column $n$. In column $j$, take the segment above its diagonal, $x=A_{1:j-1,j}$. Construct a reflector $H=I-\tau vv^H$ with $H^Hx=\beta e_{j-1}$. The entry adjacent to the diagonal remains and the entries above it are eliminated. To preserve the similarity transformation, update both sides of the leading submatrix $C=A_{1:j-1,1:j-1}$. With $y=Cv$, expanding the product gives

$$
\begin{aligned}
H^H C H &= C-\tau yv^H-\overline{\tau}vy^H
  +|\tau|^2(v^Hy)vv^H,\\
w &= \tau y-\tfrac12|\tau|^2(v^Hy)v,\\
H^H C H &= C-wv^H-vw^H.
\end{aligned}
$$

Since $v^Hy$ is real, the last two terms form a paired Hermitian rank update. Pack the $v,w$ vectors generated in a panel into $V,W$ and update the remaining blocks with $C\leftarrow C-WV^H-VW^H$. The distributed implementation combines the contributions to the Hermitian matrix-vector product. Each rank updates its own blocks of $C$. The ordinary path can complete the stored triangle first. The path that works directly with lower-triangular storage views it as a logical upper triangle and exchanges the row and column communication axes. See [tridiagonal reduction](../../../src/Eigensolver/one_stage/phetrd.cpp) and [backtransformation](../../../src/Eigensolver/one_stage/punmtr_trd.cpp).

### Two-stage PHE2HB and PHB2ST

1. Find $Q_1$ that reduces the dense matrix to a band matrix of half-bandwidth $b$, $A_{\rm band}=Q_1^HAQ_1$. In the upper triangle, column $j$ keeps its band-edge entry in row $j-b$, and the reflector eliminates the entries above it. The code factors QL panels from right to left and applies each group of reflectors to the leading submatrix using matrix multiplication.
2. Find $Q_2$ that reduces the band matrix to $T=Q_2^HA_{\rm band}Q_2$. Eliminating an in-band entry with a local transformation can create a nonzero entry outside the band further along the diagonal. Chase it until it exits the matrix. The implementation can use Givens rotations or Householder reflectors.
3. Once the tridiagonal solve gives $Z$, replay the second-stage transformations to form $Q_2 Z$, then apply the first-stage reflectors to obtain $X=Q_1(Q_2 Z)$. An eigenvalues-only solve skips the backtransformation.

The first stage processes distributed dense panels. The second updates along the band and records transformations when the eigenvectors are requested. See [dense to band](../../../src/Eigensolver/two_stage/phe2hb.cpp), [band to tridiagonal](../../../src/Eigensolver/two_stage/phb2st.cpp), and the [two-stage driver](../../../src/Eigensolver/two_stage/pheevd_two_stage.cpp).

## Tridiagonal divide and conquer with PSTEDC

1. Cut the coupling $\gamma=T_{m,m+1}$ between rows $m$ and $m+1$. Set $\rho=|\gamma|$ and subtract $\rho$ from the adjacent diagonal entry in each half. With the adjusted blocks $T_1,T_2$,

   $$
   T=\operatorname{diag}(T_1,T_2)+\rho zz^T,\qquad
   z=\begin{bmatrix}e_m\\ \operatorname{sign}(\gamma)e_1\end{bmatrix}.
   $$

   The rank-one correction restores the two diagonal entries and the coupling $\gamma$. If $\gamma=0$, the two subproblems are independent.

2. Solve the two subproblems recursively. In the basis of the child eigenvectors, $Q_0=\operatorname{diag}(Q_1,Q_2)$ gives $Q_0^TTQ_0=D+\rho vv^T$. Here $D$ contains the child eigenvalues on its diagonal and $v=Q_0^Tz$. For the nondeflated part, $(D-\lambda I)u=-\rho v(v^Tu)$ gives

   $$
   1+\rho\sum_i\frac{v_i^2}{d_i-\lambda}=0,\qquad
   u\propto(D-\lambda I)^{-1}v.
   $$

3. At each merge, handle the deflated eigenpairs first, then solve for the remaining roots. When eigenvectors are needed, normalize $u$ and transform with $Q_0u$ to recover the coordinates of the parent problem. The parent uses only the two child eigenvector rows adjacent to the cut to construct $v$. The eigenvalues-only path keeps the endpoint rows for the next outer cut. Explicit eigenvectors use a distributed row layout.

See [PSTEDC recursion and merge](../../../src/Eigensolver/pstedc_run.cpp).

### Requesting a subset of the eigenvectors

When `DDLA_EIG_TRIDIAGONAL=selected` selects the applicable partial-vector path, the method uses bisection and distributed inverse iteration. For a trial shift $\sigma$, the Sturm count for $T-\sigma I$ gives the number of eigenvalues to the left of $\sigma$. Bisection uses that count to narrow the interval. For a selected $\lambda$, repeatedly solve $(T-\sigma I)y=x$ and normalize. A shift close to $\lambda$ amplifies the corresponding eigenvector component. Eigenvectors for close eigenvalues in a cluster are also reorthogonalized. The driver returns all $n$ eigenvalues and backtransforms only the requested vectors. See the [selected tridiagonal eigenvectors](../../../src/Eigensolver/selected_tridiagonal_core.cpp) and [selection policy](../../../README.md#hermitian-and-tridiagonal-eigensolvers).

## Generalized eigenproblems with PHEGVD

For $Ax=\lambda Bx$, assume $B$ is positive definite. Start with the Cholesky factorization $B=LL^H$ and substitute $y=L^Hx$.

$$
A L^{-H}y=\lambda Ly
\quad\Longrightarrow\quad
(L^{-1}AL^{-H})y=\lambda y.
$$

PHEGST uses the factor to reduce $A$ to the standard Hermitian problem in parentheses. After the standard eigensolve, solve $L^Hx=y$ to recover $x$. For an upper-triangular factor $B=U^HU$, the standard matrix is $U^{-H}AU^{-1}$, and the recovery solve is $Ux=y$. See [PHEGST](../../../src/Eigensolver/phegst.cpp) and [PHEGVD](../../../src/Eigensolver/phegvd.cpp).

## Partial iteration with Chebyshev filtering

`pheevd_chebyshev` uses $q=\text{nev}+\text{nex}$ basis vectors to approximate the eigenspace associated with the lowest eigenvalues. Linearly map the unwanted spectral interval to $[-1,1]$ and let $\widetilde A$ be the scaled operator. For the current set of vectors $Y$, compute the filtered vectors using

$$
Y_0=Y,\qquad Y_1=\widetilde A Y,\qquad
Y_{j+1}=2\widetilde A Y_j-Y_{j-1}
$$

Chebyshev polynomials are bounded inside the interval. The wanted directions outside it are amplified relative to the unwanted ones. Each operator application uses distributed matrix multiplication. Distributed QR orthonormalizes the filtered vectors into $V$. Solve the small projected problem $V^HAV=S\Theta S^H$, form the approximate eigenvectors as the columns of $VS$, and check their normalized residuals. The routine returns `nev` eigenvalues. Finding the lowest eigenspace also depends on sufficient overlap between the initial subspace and the target directions. See the [iteration driver](../../../src/Eigensolver/chebyshev.cpp) and the [public interface](../../../README.md#partial-iterative-hermitian-eigenproblems).
