# 奇异值分解

[返回算法指南](README.md) · [English](en/svd.md)

设 $A\in\mathbb C^{m\times n}$，$k=\min(m,n)$。PGESVD 的目标是 $A=U\Sigma V^H$ 的经济型分解，$U$ 有 $k$ 列，$V^H$ 有 $k$ 行，可分别省略两侧向量。

## PGEBRD 交替消列和消行

先看 $m\ge n$。把当前列的活动部分记为 $x$。用左反射使 $H^H x=\beta e_1$，只留下对角元。在左反射更新完后，把同一行从超对角位置开始的活动片段记为 $r$。再构造右反射 $G$ 使 $rG=\eta e_1^T$，只留下超对角元。右反射的活动列从下一列开始，所以刚得到的对角元保持。两步形成

$$
H^H A_{\rm active}G =
\begin{bmatrix}
  \beta & \eta e_1^T\\
  0 & A_{\rm next}
\end{bmatrix}.
$$

下一步进入右下角的 $A_{\rm next}$。归纳可得 $Q^HAP=B$，其中 $Q$ 和 $P$ 分别由所有左、右反射按序相乘，$B$ 的活动方阵是上双对角。对 $m<n$，先做右反射再做左反射，留下下双对角。复数反射生成时也选定相位，使送给双对角求解器的对角和邻接对角为实数。

面板保存两组反射和对应的 $\tau$。分布式的左右操作读取不同方向的片段。合并一组反射后，可写成余块的两组秩更新 $C\leftarrow C-VY^H-XW^H$，其中 $V,W$ 分别存左、右反射，$X,Y$ 汇总面板引起的更新，余块持有者用本地矩阵乘法累加。见 [PGEBRD 面板和双对角化](../../src/SVD/pgebrd.cpp)。

## PBDSDC 合并两个双对角子问题

以上双对角为例，沿中间的一行切开。令 $\widehat B$ 为将切口行清零后的矩阵，$b^T$ 为原来的切口行。这个切口两边的活动矩形子块可以分别求 SVD。把原行加回去，

$$
B=\widehat B+e_i b^T,\qquad
B^TB=\widehat B^T\widehat B+bb^T,
$$

其中交叉项为零，因为 $\widehat B^T e_i=0$。由两个子 SVD 的右向量构成的正交基 $V_0$ 能对角化 $\widehat B^T\widehat B$。在这个基里，

$$
V_0^T B^T B V_0=D+zz^T,\qquad z=V_0^T b.
$$

$D$ 的元素是子奇异值的平方以及切分引入的零。合并就变成由一个耦合向量更新这些子奇异值，并将合并得到的向量乘回子向量基。这个恒等式解释耦合从哪里来。代码直接使用双对角奇异值的 LASD 型消减与求根步骤，按行分布左右因子并合并向量。只求奇异值的 PGESVD 路径使用 dqds，双对角求值只需线性存储。见 [双对角分治](../../src/SVD/pbdsdc.cpp) 和 [SVD 驱动](../../src/SVD/pgesvd.cpp)。

## 从双对角因子恢复 U 和 V

把活动双对角方阵分解为 $B_k=U_B\Sigma V_B^T$。对高矩阵，在 $U_B$ 下方补零行得到 $m\times k$ 的 $\widetilde U_B$。对宽矩阵，在 $V_B^T$ 右侧补零列得到 $k\times n$ 的 $\widetilde V_B^H$。于是

$$
A=QBP^H=(Q\widetilde U_B)\Sigma(\widetilde V_B^H P^H).
$$

这就是为什么左输出应用 $Q$、右输出应用 $P^H$，且按调用请求省略对应一侧。PUNMBR 使用保存的反射来应用这些变换。见 [PUNMBR](../../src/SVD/punmbr.cpp)。

## 高宽比大时先做 QR

对高矩阵，如果启用且符合 QR 路径的布局条件，先算 $A=Q_1 R$，其中 $R$ 为 $k\times k$，$Q_1$ 有 $k$ 个正交列。只对 $R$ 做双对角化和 SVD，设 $R=U_R\Sigma V_R^H$，直接得到

$$
A=(Q_1U_R)\Sigma V_R^H.
$$

宽矩阵用 $A^H=Q_1 R$，因此 $A=V_R\Sigma(Q_1U_R)^H$。这样大矩阵上只做单侧 QR，双对角化留在小方阵上。库默认走直接双对角化。`DDLA_SVD_SHAPE=qr` 允许高宽比至少为 4 且符合分布式布局检查的调用使用这条路径。见 [形状判定与执行](../../src/SVD/pgesvd.cpp)。
