# Cholesky 与 LDLᵀ/LDLᴴ

[返回算法指南](README.md) · [English](en/cholesky-ldlt.md)

## 标准 Cholesky

先考虑 Hermitian 正定矩阵 $A=LL^H$，目标是得到下三角 $L$。分块乘开，

$$
\begin{bmatrix}A_{11}&A_{21}^H\\ A_{21}&A_{22}\end{bmatrix}
=
\begin{bmatrix}L_{11}&0\\L_{21}&L_{22}\end{bmatrix}
\begin{bmatrix}L_{11}^H&L_{21}^H\\0&L_{22}^H\end{bmatrix}.
$$

1. 对角块给出 $A_{11}=L_{11}L_{11}^H$，只有拥有对角块的 rank 调用本地 POTRF。
2. 由左下块 $A_{21}=L_{21}L_{11}^H$，把 $L_{11}$ 送到拥有当前块列的进程，用右侧 TRSM 求 $L_{21}$。
3. 右下块给出下一个正定余块 $A_{22}-L_{21}L_{21}^H$。分布式实现准备块列及其伴随布局；各 rank 更新持有的选中三角。对角块用 HERK，非对角块用 GEMM 或批量 GEMM。

上三角版本满足 $A=U^HU$，相应以左侧 TRSM 解 $U_{12}$，余块减去 $U_{12}^HU_{12}$。`ppotrs` 重用这个因子解两个三角系统。例如左侧下三角先解 $LY=B$，再解 $L^H X=Y$。右侧系统按乘积从右往左消去。`pposv` 把分解和求解串起来，分解报出非正主元时返回对应的 `INFO`。

对应 [PPOTRF](../../src/Cholesky/ppotrf.cpp)、[PPOTRS](../../src/Cholesky/ppotrs.cpp)、[PPOSV](../../src/Cholesky/pposv.cpp)。

## 右下角 Cholesky

`ppotrf_bottom_right` 从最后一个对角块往左上角推进。以上三角为例，这个入口采用 $A=UU^H$。按当前右下块切分，

$$
\begin{bmatrix}A_{11}&A_{12}\\A_{12}^H&A_{22}\end{bmatrix}
=
\begin{bmatrix}U_{11}&U_{12}\\0&U_{22}\end{bmatrix}
\begin{bmatrix}U_{11}^H&0\\U_{12}^H&U_{22}^H\end{bmatrix}.
$$

先由 $A_{22}=U_{22}U_{22}^H$ 求右下角因子，再解 $U_{12}U_{22}^H=A_{12}$。左上块接收更新 $A_{11}\leftarrow A_{11}-U_{12}U_{12}^H$。下三角模式对应 $A=L^HL$，以同样的方向更新。这个入口要求方形进程网格和方形描述符块；标准的 `ppotrf` 约定在上一节。

对应 [PPOTRF_BOTTOM_RIGHT](../../src/Cholesky/ppotrf_bottom_right.cpp)。

## Cholesky 求逆

若 $A=LL^H$，先用 [PTRTRI](triangular.md#下三角求逆) 得到 $X=L^{-1}$，再计算 $A^{-1}=X^H X$。若用上三角 $A=U^HU$，先得到 $X=U^{-1}$，再计算 $A^{-1}=XX^H$。

以上三角为例，输出块 $(i,j)$（$i\le j$）的积是

$$
(XX^H)_{ij}=\sum_{k\ge j} X_{ik}X_{jk}^H.
$$

$k=j$ 这一项带有三角对角块。它由本地三角乘积处理，输出对角上的平方式由 LAUUM/HERK 处理。后面的矩形项可以分给持有不同 $k$ 的进程，各算局部贡献，再把结果归约给输出块的拥有者。下三角用 $X^H X$ 的镜像展开。整个计算只写所选三角。

对应 [PPOTRI](../../src/Cholesky/ppotri.cpp)。

## 半正定矩阵的截断主元 Cholesky

`ppstrf` 逐列构造低秩因子。设前 $k$ 列已得 $L_k$，剩余矩阵概念上是 $R=A-L_kL_k^H$。代码保存残差对角 $d_i=R_{ii}$，按以下顺序生成一列：

1. 在尚未选择的位置中归约出最大 $d_p$，并计算残差迹 $\sum_i d_i$。达到迹容差或最高秩时停止。
2. 读取所选的原矩阵列，按 $r=A_{:,p}-L_k(L_k)_{p,:}^H$ 形成残差列。
3. 令 $\ell=r/\sqrt{d_p}$，更新 $d_i\leftarrow d_i-|\ell_i|^2$。已选的旧位置在新列置零。把这一列接到 $L_k$ 后面继续。

输出 $L$ 按原始行顺序分成连续行段，`piv` 给出按顺序选中的一基原始索引。输入 $A$ 保持原样。整个活动残差矩阵只出现在推导里，源码通过原始列、已有因子和对角向量构造本轮更新。

对应 [PPSTRF](../../src/Cholesky/ppstrf.cpp)。

## 不定矩阵的 LDLᵀ / LDLᴴ

对 Hermitian 矩阵采用 $PAP^T=LDL^H$ 的数学记号。对称问题将 $H$ 换成 $T$。这里 $L$ 的对角为 1，$D$ 的对角块可以是 $1\times1$ 或 $2\times2$。以当前选中的 $D_{11}$ 为例，分块相乘得到

$$
A_{21}=L_{21}D_{11},\qquad
A_{22}^{(\mathrm{next})}=A_{22}-L_{21}D_{11}L_{21}^H.
$$

1. 有主元路径用 Bunch–Kaufman 准则在当前列和候选行之间比较对角和非对角大小，选择一个标量或一个 $2\times2$ 主元块，并对称交换行、列。
2. 用 $D_{11}$ 解出本轮乘子 $L_{21}$。令 $W=L_{21}D_{11}$，则余块更新为 $A_{22}-WL_{21}^H$。代码以 panel 缓冲保存需要参与更新的列。
3. 求解时先按主元重排右端项，依次解 $L$、$D$、$L^H$，再撤销重排。标量 $D$ 用倒数缩放，$2\times2$ 的两行要用一对尚未覆盖的右端项一起求解。

$D$ 的非对角耦合和乘子共用矩阵存储。代码按 LAPACK 风格的主元记录解释其中的交换和 $2\times2$ 块。无主元版本使用标量对角块，逐步做相同的 Schur 补更新。上三角输入按逆方向处理。

对应 [P(H/S)ETRF 的分布式主体](../../src/LDLT/phetrf.cpp)、[P(H/S)ETRS 的分布式主体](../../src/LDLT/phetrs.cpp)、[PSYTRF](../../src/LDLT/psytrf.cpp)。
