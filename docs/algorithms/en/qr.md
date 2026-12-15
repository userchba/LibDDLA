# QR, QL, LQ, RQ, and least squares

[Algorithm guide](README.md) · [简体中文](../qr.md)

## Eliminating a column with a Householder reflector

Let $x$ be the segment of the current column beginning at its diagonal entry. Seek a unitary reflector $H$ such that $H^H x=\beta e_1$. In the nontrivial real case, choose $\beta=-\operatorname{sign}(x_1)\|x\|_2$ using the positive sign when $x_1=0$, and construct

$$
v=x-\beta e_1,\qquad \tau=2/(v^T v),\qquad H=I-\tau vv^T.
$$

Since $v^Tv=2v^Tx$, we get $Hx=x-v=\beta e_1$. For complex input, LARFG generates $v,\tau,\beta$ satisfying $H^H x=\beta e_1$ with $H=I-\tau vv^H$. The implementation uses an implicit one as the first entry of the reflector vector and stores the rest in the eliminated positions. It stores $\beta$ on the diagonal and saves $\tau$ separately.

Partition the active matrix into the current column $x$ and the trailing columns $C$. The same reflector updates both.

$$
H^H[x,\ C]=[\beta e_1,\ C-v(\overline{\tau}\,v^HC)].
$$

Only the diagonal entry remains in the active portion of the current column. The next step begins one row down and one column to the right. Repeating gives $R=H_k^H\cdots H_1^H A$, so $A=QR$ with $Q=H_1\cdots H_k$.

## From column updates to a panel update

Factor a group of columns and assemble their reflector vectors $v_1,\dots,v_b$ into $V$. Let $Q_b=H_1\cdots H_b$. With two reflectors,

$$
H_1H_2=I-\tau_1v_1v_1^H-\tau_2v_2v_2^H+
\tau_1\tau_2 v_1(v_1^H v_2)v_2^H.
$$

This is $I-VTV^H$ with $T_{11}=\tau_1,\ T_{22}=\tau_2,\ T_{12}=-\tau_1\tau_2 v_1^H v_2$, and $T_{21}=0$. Multiplying $Q_b=I-VTV^H$ by another reflector $I-\tau vv^H$ gives the forward LARFT recurrence.

$$
V_{\rm new}=[V,\ v],\qquad
T_{\rm new}=\begin{bmatrix}T&-\tau T(V^Hv)\\0&\tau\end{bmatrix}.
$$

During factorization, applying the panel to the trailing matrix $C$ gives

$$
W=V^HC,\qquad W\leftarrow T^H W,\qquad C\leftarrow C-VW.
$$

These steps express the update outside the panel as matrix multiplications and a small triangular matrix multiplication. Within the panel, each column still depends on the preceding ones.

The ranks in the owning process column hold the distributed panel. The default $\texttt{gather}$ path (`GatheredQrPanel`) gathers the panel to one rank in that column, factors it and builds $T$, scatters the updated rows, and broadcasts $T$. The $\texttt{inplace}$ path (`InplaceQrPanel`) generates reflectors column by column cooperatively across the owning column, updates trailing panel columns, and reduces $V^H V$. The outer `DistributedQr` driver arranges each blocked step as panel factorization, row broadcast of $[V \mid T]$, factor export, and trailing-matrix update; after $V,T$ are broadcast along process rows, each rank computes its partial product for $V^HC$ and reduces it along the process column. See the [panel factorization](../../../src/QR/pgeqr2_panel.cpp) and [factorization driver](../../../src/QR/pgeqrf.cpp).

## The same reflectors give QL, LQ, and RQ

- **QR** moves left to right and eliminates the entries below the diagonal of the current column.
- **QL** moves right to left, keeps an entry at the lower end of the active column, and eliminates the entries above it. The reflectors still act from the left, giving $A=QL$.
- **LQ** applies QR to $A^H$. From $A^H=\widehat Q\widehat R$, we get $A=\widehat R^H\widehat Q^H$, hence $L=\widehat R^H$ and $Q=\widehat Q^H$.
- **RQ** applies QL to $A^H$. From $A^H=\widehat Q\widehat L$, we get $A=\widehat L^H\widehat Q^H$, hence $R=\widehat L^H$ and $Q=\widehat Q^H$.

The distributed LQ and RQ implementations (`DistributedRowFactorization`) reuse the QR/QL kernels in three phases: conjugate-transposing the input, factoring under `TransposedGrid`, and conjugate-transposing the output back. See [QR and QL](../../../src/QR/pgeqrf.cpp) and [LQ and RQ](../../../src/QR/pgelqf.cpp).

## Applying Q, forming Q, and solving least squares

`ReflectorApplication` executes `PORMQR` / `PORGQR` panel by panel according to the requested operation order: gathering panel reflectors, building compact-WY factor $T$, extracting the local view, and updating the target matrix (while single-process `ORMQR` / `ORGQR` wrap local LAPACK and GPU solver routines directly). In $Q^HC=H_k^H\cdots H_1^HC$, for instance, $H_1^H$ acts first. `PORGQR` forms $Q$ by saving reflector tails, initializing the identity, and applying the reflectors. It also implements the complex `UNGQR` semantics. See the [local](../../../src/QR/ormqr.cpp) and [distributed](../../../src/QR/pormqr.cpp) implementations for applying and forming Q.

For full-column-rank $A$ with $m\ge n$, write $Q^HA=\begin{bmatrix}R\\0\end{bmatrix}$. Apply the same reflectors to the right-hand side $B$ and write $Q^HB=\begin{bmatrix}B_1\\B_2\end{bmatrix}$. Then

$$
\|AX-B\|_F^2=\|RX-B_1\|_F^2+\|B_2\|_F^2.
$$

`DistributedLeastSquares` (`PGEQRS`) splits this into two phases: applying $B\leftarrow Q^HB$, then solving the upper triangular system $RX=B_1$ on the leading $n$ rows. The remaining rows hold the transformed residual components. See [PGEQRS](../../../src/QR/pgeqrs.cpp).
