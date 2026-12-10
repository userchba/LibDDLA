# LU 分解、求解与求逆

[返回算法指南](README.md) · [English](en/lu.md)

约定 $P$ 作用在 $A$ 的左侧，收集分解时的行交换，因此带主元的分解满足

$$
PA=LU.
$$

$L$ 的对角隐含为 1，$U$ 的对角显式存储。通常原矩阵的严格下三角存 $L$，对角和上三角存 $U$。计算主元、后续求解和求逆必须使用同一套交换约定。

## 从一列消元到块更新

在消元步 $k$，先在当前列剩余区间中选主元并交换行。设交换后主元为 $u_{kk}$。为了消掉其下方的元素，令

$$
\ell_{ik}=a_{ik}/u_{kk},\qquad
a_{ij}\leftarrow a_{ij}-\ell_{ik}a_{kj}\quad(i,j>k).
$$

按列保存乘子并做一次外积更新。代码的除法阶段是倒数缩放（RSCL），随后做秩一更新。把连续若干列聚成一个 panel，就能把余块上若干次秩一更新合成 GEMM。

设 $\widetilde A$ 是本轮交换已作用到的矩阵块。把剩余问题乘开，

$$
\begin{bmatrix}
\widetilde A_{11}&\widetilde A_{12}\\
\widetilde A_{21}&\widetilde A_{22}
\end{bmatrix}
=
\begin{bmatrix}L_{11}&0\\L_{21}&I\end{bmatrix}
\begin{bmatrix}U_{11}&U_{12}\\0&A_{22}^{(\mathrm{next})}\end{bmatrix}.
$$

1. 分解当前 panel，得到 $L_{11},L_{21}$ 和 $U_{11}$。主元交换还要应用到 panel 之外的列，包含以前已经存放的 $L$ 乘子。
2. 解 $L_{11}U_{12}=\widetilde A_{12}$，得到 $U$ 的块行。
3. 由右下角方程得到 $A_{22}^{(\mathrm{next})}=\widetilde A_{22}-L_{21}U_{12}$。广播 $L$ 块列和 $U$ 块行，拥有余块的 rank 各做本地 GEMM。

`pgetrf` 在当前 panel 的整段活动行内选部分主元。默认 `inplace` 在分布式 panel 上完成消元，`gather` 把当前工作窗口交给一个 rank 分解，再把结果散回。C++ 的 `DistributedLu` 把 panel 分解、应用交换、广播 $L$、解 $U$、广播 $U$ 和更新余块写成连续阶段。普通 `IPIV` 记录一基全局行号，按进程行分布，并在进程列之间复制。复数主元比较采用 BLAS AMAX 的 $|\Re z|+|\Im z|$。

分解如果报出正 `INFO`，立即返回失败位置。已写的区间可能有部分结果，后缀主元也可能尚未写入。只有 `INFO=0` 时才能把因子和主元传给下游例程。

对应 [PGETRF](../../src/LU/pgetrf.cpp)、[PGETF2](../../src/LU/pgetf2.cpp)、[gather panel](../../src/LU/lu_panel.cpp)。

## 分块主元与无主元

`pgetrf_bpiv` 只在当前对角块的行范围内选主元。这样对角块拥有者可以本地分解 $P_1A_{11}=L_{11}U_{11}$，并把同样的行交换施加到这个块行上的其余列。此时 panel 下方的行没有参与对角块分解，$L_{21}$ 还需要单独求出来。

$$
L_{11}U_{12}=P_1A_{12},\qquad
L_{21}U_{11}=A_{21},\qquad
A_{22}^{(\mathrm{next})}=A_{22}-L_{21}U_{12}.
$$

这两次 TRSM 分别解右侧的块行和下方的块列。块相对的主元下标由 `pgetrs_bpiv`、`pgetri_bpiv` 消费。标准部分主元用的全局下标和块相对下标是两种不同格式。`pgetrf_nopiv` 使用同一个块循环，取 $P_1=I$，对角分解使用本地无主元 LU。比较三种方法时要保持主元约定和输入条件一致。

对应 [PGETRF_BPIV](../../src/LU/pgetrf_bpiv.cpp)、[PGETRF_NOPIV](../../src/LU/pgetrf_nopiv.cpp)。

## LU 求解

从 $PA=LU$ 得 $A=P^T LU$。左侧系统 $AX=B$ 左乘 $P$，于是先做行交换得到 $PB$，再依次解

$$
LY=PB,\qquad UX=Y.
$$

右侧系统 $XA=B$ 给出 $(XP^T)LU=B$，先从右侧解 $YU=B$，接着解 $ZL=Y$，最终 $X=ZP$。令 $\star$ 为转置或共轭转置。四种基本组合的顺序为

| 系统 | 从左到右执行的方程或变换 |
| --- | --- |
| $AX=B$ | $LY=PB$，$UX=Y$ |
| $XA=B$ | $YU=B$，$ZL=Y$，$X=ZP$ |
| $A^\star X=B$ | $U^\star Y=B$，$L^\star Z=Y$，$X=P^TZ$ |
| $XA^\star=B$ | $YL^\star=BP^T$，$XU^\star=Y$ |

`pgetrs` 消费现有因子。`pgesv` 把分解和求解放在一个入口，并在分解成功后进入求解。主元应用由 `plapiv` 或对应的分块交换实现，三角子系统用 [PTRTRS](triangular.md#三角求解) 求解。

对应 [PGETRS](../../src/LU/pgetrs.cpp)、[PGETRS_BPIV](../../src/LU/pgetrs_bpiv.cpp)、[PGESV](../../src/LU/pgesv.cpp)、[PLAPIV](../../src/PBLAS/plapiv.cpp)。

## LU 求逆

由 $PA=LU$ 连续乘上逆矩阵，

$$
A^{-1}=U^{-1}L^{-1}P.
$$

先用 [PTRTRI](triangular.md#上三角求逆) 把 $U$ 原位变成 $B=U^{-1}$，严格下三角仍存 $L$。下一步只需求 $XL=B$。对第 $j$ 块列，设 $R$ 是它右侧的列。因为 $L$ 为下三角，

$$
X_j L_{jj}=B_j-X_RL_{Rj}.
$$

1. 从右向左，每轮先保存当前列中还要读的严格下三角 $L$，再在同一列区域形成右端项 $B_j$。$U^{-1}$ 在严格下三角的数学值是 0。
2. 用已解出的 $X_R$ 做 GEMM，减去 $X_R L_{Rj}$。分布式实现按列段组织部分乘积，按需要重分布并归约。
3. 对 $L_{jj}$ 做右侧单位下三角求解，把结果写回原列。一直推进到最左列，就得到 $X=U^{-1}L^{-1}$。
4. 将 $P$ 从右侧乘上去。若分解顺序为 $S_1,S_2,\ldots,S_m$，则 $P=S_m\cdots S_2S_1$。因此右乘 $P$ 应依次执行 $S_m,\ldots,S_1$ 的**列交换**，这就是 `apply_backward_column_swaps`。

C++ 的 `LuInverse` 依次执行 `invert_upper_factor`、`solve_with_lower_factor`、`apply_backward_column_swaps`。只有当前列带及其更新所需的临时区，$L^{-1}$ 无需存成另一张矩阵。单独求解成功分解得到的系统时，可以直接调用 `PGETRS`。

对应 [PGETRI](../../src/LU/pgetri.cpp)、[PGETRI_BPIV](../../src/LU/pgetri_bpiv.cpp)、[PGETRI_NOPIV](../../src/LU/pgetri_nopiv.cpp)。
