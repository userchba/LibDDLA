# 本征值与本征向量

[返回算法指南](README.md) · [English](en/eigen.md)

## 把 Hermitian 矩阵化为三对角

设 $A=A^H$，要解 $AX=X\Lambda$。若找到酉矩阵 $Q$ 使 $T=Q^HAQ$ 为实对称三对角，代入 $X=QZ$ 就得到 $TZ=Z\Lambda$。因此先化简矩阵，再解三对角问题，最后按需要算 $X=QZ$。

### 一阶段 P(H/S)ETRD

从第 $n$ 列向左走。取第 $j$ 列对角线上方的片段 $x=A_{1:j-1,j}$。生成反射 $H=I-\tau vv^H$ 使 $H^Hx=\beta e_{j-1}$，由此保留紧邻对角线的元素，并消掉它上方的元素。为保持相似变换，左上方余块 $C=A_{1:j-1,1:j-1}$ 的左右两边都要更新。令 $y=Cv$，展开有

$$
\begin{aligned}
H^H C H &= C-\tau yv^H-\overline{\tau}vy^H
  +|\tau|^2(v^Hy)vv^H,\\
w &= \tau y-\tfrac12|\tau|^2(v^Hy)v,\\
H^H C H &= C-wv^H-vw^H.
\end{aligned}
$$

因为 $v^Hy$ 为实数，最后两项是配对的 Hermitian 秩更新。面板里连续生成反射，可以把多个 $v,w$ 组成 $V,W$，对余块做 $C\leftarrow C-WV^H-VW^H$。分布式实现要为 Hermitian 矩阵向量乘积聚合相关进程的贡献，余块更新则由各自的拥有者执行。普通路径可先补全输入三角；保留下三角存储的路径把下三角作为逻辑上三角访问，相应交换行列通信轴。见 [三对角化](../../src/Eigensolver/one_stage/phetrd.cpp) 和 [反变换](../../src/Eigensolver/one_stage/punmtr_trd.cpp)。

### 两阶段 PHE2HB → PHB2ST

1. 首先找 $Q_1$，把稠密矩阵化成半带宽为 $b$ 的矩阵 $A_{\rm band}=Q_1^HAQ_1$。上三角的第 $j$ 列保留第 $j-b$ 行的带边元素，反射将它上面的元素消掉。代码从右往左做 QL 面板分解，聚合一组反射后用矩阵乘法更新左上余块。
2. 再找 $Q_2$，把带矩阵化成 $T=Q_2^HA_{\rm band}Q_2$。一次局部变换消去一个带内元素时，可能在靠后的位置产生新的带外非零元。沿对角线继续消去这个非零元，直到它退出矩阵。具体路径可用 Givens 旋转或 Householder 反射。
3. 三对角问题给出 $Z$ 以后，先重放第二阶段的变换形成 $Q_2 Z$，再应用第一阶段的反射形成 $X=Q_1(Q_2 Z)$。只求值时省去向量反变换。

第一阶段处理分布式稠密面板，第二阶段沿带区更新并在求向量时保存变换记录。见 [稠密到带](../../src/Eigensolver/two_stage/phe2hb.cpp)、[带到三对角](../../src/Eigensolver/two_stage/phb2st.cpp) 和 [两阶段驱动](../../src/Eigensolver/two_stage/pheevd_two_stage.cpp)。

## 三对角的分治 PSTEDC

1. 在第 $m$ 和 $m+1$ 行之间切断耦合 $\gamma=T_{m,m+1}$。令 $\rho=|\gamma|$，并把两侧相邻的对角元分别减去 $\rho$。记调整后的子块为 $T_1,T_2$，则

   $$
   T=\operatorname{diag}(T_1,T_2)+\rho zz^T,\qquad
   z=\begin{bmatrix}e_m\\ \operatorname{sign}(\gamma)e_1\end{bmatrix}.
   $$

   秩一项把两个对角元和跨边界的 $\gamma$ 加回去。若 $\gamma=0$，两个子问题独立。

2. 递归解出两个子块。以子本征向量为基，令 $Q_0=\operatorname{diag}(Q_1,Q_2)$，得到 $Q_0^TTQ_0=D+\rho vv^T$，其中 $D$ 是子本征值组成的对角矩阵，$v=Q_0^Tz$。对未消减的分量，从 $(D-\lambda I)u=-\rho v(v^Tu)$ 推出

   $$
   1+\rho\sum_i\frac{v_i^2}{d_i-\lambda}=0,\qquad
   u\propto(D-\lambda I)^{-1}v.
   $$

3. 合并时先处理可直接保留的本征对，再求剩余根。需要向量时，归一化 $u$ 并用 $Q_0u$ 回到父问题的坐标。父层只需两个子问题靠近切口的本征向量行来构造 $v$。只求值时继续保留供更外层切口使用的端点行；显式向量走分布式行布局。

见 [PSTEDC 递归与合并](../../src/Eigensolver/pstedc_run.cpp)。

### 只请求一部分向量

显式选择 `DDLA_EIG_TRIDIAGONAL=selected` 时，适用的部分向量路径用二分和分布式逆迭代。三对角矩阵减去试探移位 $\sigma I$ 后，由 Sturm 计数可知道 $\sigma$ 左边有多少个本征值，据此不断缩小区间。对选中的 $\lambda$，反复解 $(T-\sigma I)y=x$ 并归一化；接近 $\lambda$ 的移位使对应分量在解里放大。聚簇中的近重根向量还要彼此正交化。驱动仍返回全部 $n$ 个本征值，仅反变换请求的向量。见 [选定三对角本征向量](../../src/Eigensolver/selected_tridiagonal_core.cpp) 和 [选择策略](../../README.md#hermitian-and-tridiagonal-eigensolvers)。

## 广义问题 PHEGVD

对 $Ax=\lambda Bx$，要求 $B$ 正定。从 Cholesky 分解 $B=LL^H$ 出发，令 $y=L^Hx$，代入即得

$$
A L^{-H}y=\lambda Ly
\quad\Longrightarrow\quad
(L^{-1}AL^{-H})y=\lambda y.
$$

PHEGST 用因子把 $A$ 化为括号里的标准 Hermitian 问题。标准本征求解结束后解 $L^Hx=y$ 恢复 $x$。若存的是上三角因子 $B=U^HU$，标准矩阵是 $U^{-H}AU^{-1}$，恢复时解 $Ux=y$。见 [PHEGST](../../src/Eigensolver/phegst.cpp) 和 [PHEGVD](../../src/Eigensolver/phegvd.cpp)。

## Chebyshev 部分迭代

`pheevd_chebyshev` 用 $q=\text{nev}+\text{nex}$ 列近似最低本征空间。将不需要的谱区间线性映到 $[-1,1]$ 后，设缩放后的算子为 $\widetilde A$。对当前向量组 $Y$，用

$$
Y_0=Y,\qquad Y_1=\widetilde A Y,\qquad
Y_{j+1}=2\widetilde A Y_j-Y_{j-1}
$$

计算滤波后的向量组。区间内的 Chebyshev 多项式有界，区间外的目标方向相对得到放大。分布式矩阵乘法实现每次算子应用，分布式 QR 将滤波结果正交化为 $V$。再求小矩阵 $V^HAV=S\Theta S^H$，以 $VS$ 的列为近似本征向量，检查各列的归一化残差。它返回 `nev` 个本征值；定位到最低本征空间还依赖起始子空间与目标方向有足够重叠。见 [迭代驱动](../../src/Eigensolver/chebyshev.cpp) 与 [公开接口说明](../../README.md#partial-iterative-hermitian-eigenproblems)。
