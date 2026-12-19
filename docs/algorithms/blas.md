# 分布式 BLAS 与数据搬运

[返回算法指南](README.md) · [English](en/blas.md)

## 矩阵乘法 PGEMM

把输入的转置或共轭转置记入 $\widehat A=\operatorname{op}(A)$ 和 $\widehat B=\operatorname{op}(B)$。沿公共的 $K$ 维切块，则每个输出块满足

$$
C_{ij}^{\rm new}=\beta C_{ij}^{\rm old}+\alpha\sum_s\widehat A_{is}\widehat B_{sj}.
$$

由这个和式可以得到三种通信组织方式。

### AB，按 K 面板广播

1. 固定 $s$。沿进程行广播 $\widehat A_{is}$，沿进程列广播 $\widehat B_{sj}$。如果输入的分布或转置导致面板和 $C$ 的局部块对不上，先按目标相交块整理面板。
2. 持有 $C_{ij}$ 的进程执行本地 GEMM。首个面板计算 $C_{ij}\leftarrow\beta C_{ij}+\alpha\widehat A_{is}\widehat B_{sj}$，后续面板用累加系数 $1$。
3. 取下一批 $K$ 块，直到整个和式加完。GPU 路径可用两套面板缓冲区，在计算当前面板时准备下一个面板；复用前按事件等待前一次使用结束。

例如输出块 $C_{12}$ 只需要第 1 块行的 $A$ 和第 2 块列的 $B$。当 $K$ 切两块时，它依次累加 $A_{10}B_{02}$ 和 $A_{11}B_{12}$。这就是源码中 [Summa 的面板广播和本地 GEMM](../../src/PBLAS/pgemm_run.cpp)。

### BC 与 AC，按输出面板归约

把公共维上的下标集合按固定操作数的拥有者分成 $K_p$。

$$
D_{ij}^{(p)}=\sum_{s\in K_p}\widehat A_{is}\widehat B_{sj},\qquad
C_{ij}^{\rm new}=\beta C_{ij}^{\rm old}+\alpha\sum_pD_{ij}^{(p)}.
$$

- **BC** 固定 $A$。取 $B$ 的一条输出列面板，将其公共维块对齐并送到持有对应 $A$ 块的进程。各进程用自己的 $K_p$ 计算部分结果。普通非转置布局下，部分结果沿进程行归约。
- **AC** 固定 $B$。取 $A$ 的一条输出行面板，按同样的分解算局部部分和。普通非转置布局下，沿进程列归约。
- 归约结果再写到目标 $C$ 布局，对这条输出面板只应用一次 $\beta$。转置会改变公共维对应的进程轴。

因此源码的循环是广播输入面板、本地 GEMM、归约部分和、写回输出面板。按矩阵尺寸、布局、转置和通信代价选择路径。对不转置且收缩维很长（$k\ge 8\max(m,n)$）的乘积，两个输入远大于 $C$，此时选择逻辑通信量最小的路径。见 [执行阶段](../../src/PBLAS/pgemm_run.cpp) 和 [算法选择](../../src/PBLAS/pgemm_select.cpp)。

## 向量与矩阵向量运算

把分布式向量按描述符走过的行或列切成片段。若两条向量的分段不同，先取它们在逻辑下标空间的交集。例如点积按交集 $J_p$ 累加 $s_p=\sum_{i\in J_p} x_i^\star y_i$，再求 $\sum_p s_p$。DOTU 用 $x_i^\star=x_i$，DOTC 用 $x_i^\star=\overline{x_i}$。交换、复制、AXPY 和旋转也按相同的逻辑下标对齐。

NRM2 对每段保留 $(s,q)$，表示平方和 $s^2q$。合并时取尺度 $s=\max(s_a,s_b)>0$，累加 $q=(s_a/s)^2q_a+(s_b/s)^2q_b$，最后取 $s\sqrt q$。全零片段得到零。ASUM 和 IAMAX 的复数元素度量用 $|\Re x_i|+|\Im x_i|$；最大值并列时选逻辑顺序最靠前的元素。见 [向量例程](../../src/PBLAS/pblas_level1.cpp) 和 [NRM2](../../src/PBLAS/pnrm2.cpp)。

GEMV 固定输出块 $i$，每个局部矩阵块给出一项 $z_{ij}=\widehat A_{ij}x_j$。先把 $x_j$ 送到计算该项的进程，再把同一输出片段的 $z_{ij}$ 加起来，得到 $y_i\leftarrow\beta y_i+\alpha\sum_jz_{ij}$。SYMV 和 HEMV 从所存三角推导对侧块，分别用 $A_{ji}=A_{ij}^T$ 和 $A_{ji}=A_{ij}^H$。GER 的每个块只需相应两个向量片段，更新 $A_{ij}\leftarrow A_{ij}+\alpha x_i y_j^\star$。

把外积限制到存储三角便得到 SYR/HER 的秩一更新；SYR2/HER2 把两个向量交换角色再加一项。对于 HER2，更新是 $\alpha xy^H+\overline\alpha yx^H$，配对的系数保证更新仍是 Hermitian。仅本地提供的带状和压缩存储例程按同样的行列关系取有效元素。TRMV 和 TRSV 的依赖见 [三角例程](triangular.md)。见 [分布式 GEMV](../../src/PBLAS/level2/pgemv_run.cpp) 和 [Level 2 接口](../../README.md#level-2-blas-and-pblas)。

## 对称、Hermitian 与对角结构

SYRK/HERK 固定输出块 $(i,j)$ 后，对 $K$ 面板累加 $\widehat A_{is}\widehat A_{js}^T$ 或 $\widehat A_{is}\widehat A_{js}^H$。HER2K 在同一输出块累加两项

$$
C\leftarrow\beta C+\alpha\widehat A\widehat B^H+
\overline\alpha\widehat B\widehat A^H.
$$

只更新指定的三角。SYR2K 使用转置且两项系数都是 $\alpha$。SYMM/HEMM 从存储三角对称或共轭反射出所需的面板，再沿乘法公共维累加。Triangle-output GEMM 也用相同的乘积公式，写回范围限于指定三角。见 [秩更新的公共实现](../../src/PBLAS/prankk_impl.cpp)。

PDGMM 左乘对角矩阵时 $C_{ij}=x_iA_{ij}$，右乘时 $C_{ij}=A_{ij}x_j$。每个 rank 都有完整的对角向量 $x$，通过全局行列下标取出对应的 $x_i$ 或 $x_j$，在本地计算输出块。PDAM 只由对角元素的拥有者执行 $A_{ii}\leftarrow A_{ii}+\alpha$。PDIAG_LOGDET 归约对角元素的 $\log |a_{ii}|$ 与相位之和，再把相位归到主值区间 $(-\pi,\pi]$，从而避免先形成对角元素乘积。见 [PDGMM](../../src/PBLAS/pdgmm.cpp) 和 [PDIAG_LOGDET](../../src/PBLAS/pdiag_logdet.cpp)。

## 缩放、转置、重分布与批量 GEMM

PGEADD 对目标区域做 $C_{ij}\leftarrow\alpha\operatorname{op}(A)_{ij}+\beta\operatorname{op}(B)_{ij}$。对每个参与计算的输入，把目标区间映射回该输入的行列区间，再按源块和目标块的交集搬运。源和目标在同一进程时可直接做本地操作。PGEMR2D 只搬运这个对应关系上的值。Gather 把交集汇集到指定进程，scatter 把交集从指定进程拆回各拥有者。矩阵补全根据另一侧的拥有关系复制或共轭复制指定三角；Hermitian 模式还取对角元的实部。见 [PGEADD](../../src/PBLAS/pgeadd.cpp)、[PGEMR2D](../../src/PBLAS/pgemr2d.cpp) 和 [矩阵补全](../../src/Eigensolver/pherm_complete.cpp)。

单进程混合域 GEMM 可由 $AZ=A\Re Z+iA\Im Z$ 或 $ZA=\Re Z\,A+i\Im Z\,A$ 理解，其中 $A$ 是实矩阵。计算中仍按各输入的 $\operatorname{op}$ 和输出的 $\alpha,\beta$ 处理。可变尺寸的批量 GEMM 在每个条目上独立应用 GEMM 公式。两阶段接口先在一个分段内计算中间量 $C_0$，再将 $C_0$ 作为第二次乘法的左或右输入；该分段的两个阶段完成后，后续分段可以复用这些地址。见 [混合域实现](../../src/BLAS/gemm_mixed.cpp) 和 [批量接口](../../include/ddla/ddla.h)。
