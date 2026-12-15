# QR、QL、LQ、RQ 与最小二乘

[返回算法指南](README.md) · [English](en/qr.md)

## 一个 Householder 反射消掉一列

设当前列从对角元开始的片段为 $x$。要找一个酉矩阵 $H$，使 $H^H x=\beta e_1$。对于非平凡的实数情形，可以取 $\beta=-\operatorname{sign}(x_1)\|x\|_2$（$x_1=0$ 时选正号作为符号约定），再构造

$$
v=x-\beta e_1,\qquad \tau=2/(v^T v),\qquad H=I-\tau vv^T.
$$

因为 $v^Tv=2v^Tx$，所以 $Hx=x-v=\beta e_1$。复数路径由 LARFG 生成满足 $H^H x=\beta e_1$ 的 $v,\tau,\beta$，此时 $H=I-\tau vv^H$。实现用首个非零位置的约定值 $1$ 表示向量，把余下分量存回被消掉的位置，对角线保存 $\beta$，并单独保存 $\tau$。

将矩阵分成当前列 $x$ 和右侧 $C$ 后，同一个反射还须更新右侧

$$
H^H[x,\ C]=[\beta e_1,\ C-v(\overline{\tau}\,v^HC)].
$$

于是列上留下一个对角元素，下一步从下一列、下一行开始。重复以后有 $R=H_k^H\cdots H_1^H A$，也就是 $A=QR$，其中 $Q=H_1\cdots H_k$。

## 从逐列更新到面板更新

先连续分解一组列，得到包含 $v_1,\dots,v_b$ 的 $V$，令 $Q_b=H_1\cdots H_b$。以两个反射为例，

$$
H_1H_2=I-\tau_1v_1v_1^H-\tau_2v_2v_2^H+
\tau_1\tau_2 v_1(v_1^H v_2)v_2^H.
$$

因此它写成 $I-VTV^H$，其中 $T_{11}=\tau_1,\ T_{22}=\tau_2,\ T_{12}=-\tau_1\tau_2 v_1^H v_2$，且 $T_{21}=0$。把 $Q_b=I-VTV^H$ 再乘上一个 $I-\tau vv^H$，同样展开就得到 LARFT 的前向递推

$$
V_{\rm new}=[V,\ v],\qquad
T_{\rm new}=\begin{bmatrix}T&-\tau T(V^Hv)\\0&\tau\end{bmatrix}.
$$

分解阶段更新余块 $C$ 时，

$$
W=V^HC,\qquad W\leftarrow T^H W,\qquad C\leftarrow C-VW.
$$

这三步把面板外的更新写成矩阵乘法和小三角矩阵乘法。逐列分解的依赖依然留在面板内部。

分布式面板由对应进程列的多个进程持有。默认 $\texttt{gather}$ 路径由 `GatheredQrPanel` 在拥有该面板的进程列内汇集到一个 rank，分解并构造 $T$ 后散回并广播 $T$；$\texttt{inplace}$ 路径由 `InplaceQrPanel` 在这个进程列上逐列生成反射、更新同面板其余列并归约 $V^H V$。外层的 `DistributedQr` 将每个面板写成面板分解、行广播 $[V\mid T]$、导出面板因子和更新余矩阵四个连续阶段；在广播 $V,T$ 后，各进程计算自己持有的 $V^HC$ 部分和并沿进程列归约。见 [面板分解](../../src/QR/pgeqr2_panel.cpp) 和 [分解驱动](../../src/QR/pgeqrf.cpp)。

## 从同一反射得到 QL、LQ 和 RQ

- **QR** 从左往右，把当前列中对角线下方的分量消掉。
- **QL** 从右往左，从当前列尾端保留一个分量，把它上方的分量消掉。反射仍从左施加，得到 $A=QL$。
- **LQ** 对 $A^H$ 做 QR。$A^H=\widehat Q\widehat R$ 给出 $A=\widehat R^H\widehat Q^H$，取 $L=\widehat R^H$，$Q=\widehat Q^H$。
- **RQ** 对 $A^H$ 做 QL。$A^H=\widehat Q\widehat L$ 给出 $A=\widehat L^H\widehat Q^H$，取 $R=\widehat L^H$，$Q=\widehat Q^H$。

后两者的分布式实现（`DistributedRowFactorization`）通过共轭转置输入、`TransposedGrid` 下的分块 QR/QL，以及共轭转置输出三个连续阶段复用分块分解。见 [QR 和 QL](../../src/QR/pgeqrf.cpp) 与 [LQ 和 RQ](../../src/QR/pgelqf.cpp)。

## 应用 Q、生成 Q 与求解最小二乘

给定存下来的反射，`ReflectorApplication` 在 `PORMQR` / `PORGQR` 中按应用方向打包或汇总面板反射、构造块因子 $T$、提取局部视图并施加到目标矩阵（单进程 `ORMQR` / `ORGQR` 直接调用本地 LAPACK 与 GPU solver）。比如 $Q^HC=H_k^H\cdots H_1^H C$，从计算次序看最先作用的是 $H_1^H$。`PORGQR` 从单位矩阵的所需列出发生成相应的 $Q$，也涵盖复数例程 `UNGQR` 的语义。见 [本地应用与生成](../../src/QR/ormqr.cpp) 和 [分布式应用与生成](../../src/QR/pormqr.cpp)。

对于 $m\ge n$ 且满列秩的 $A$，写成 $Q^HA=\begin{bmatrix}R\\0\end{bmatrix}$。把相同的反射施加到右端 $B$，令 $Q^HB=\begin{bmatrix}B_1\\B_2\end{bmatrix}$，则

$$
\|AX-B\|_F^2=\|RX-B_1\|_F^2+\|B_2\|_F^2.
$$

所以 `DistributedLeastSquares` 在 `PGEQRS` 中先做 $B\leftarrow Q^HB$（正交左乘共轭转置），再对前 $n$ 行求解 $RX=B_1$（上三角求解）。余下行对应变换后的残差分量。见 [PGEQRS](../../src/QR/pgeqrs.cpp)。
