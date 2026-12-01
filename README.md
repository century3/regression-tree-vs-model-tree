# 回归树与模型树（《机器学习实战》第 9 章 · Python 3）

本项目是《机器学习实战》（*Machine Learning in Action*）第 9 章“树回归”的 Python 3 实现，适配 NumPy 2.x 与新版 matplotlib。内容包括：

- **回归树**（CART）：叶节点是一个常数
- **模型树**：叶节点是一个线性模型
- 预剪枝（`tolS`、`tolN`）与后剪枝（`prune`）
- 在 bikeSpeedVsIq 数据集上比较回归树、模型树与普通线性回归
- 用 Tkinter 交互式调整参数的 GUI（`treeExplore.py`）

README 后半部分推导了这些方法背后的数学原理，并给出实验结果。

## 目录

- [文件说明](#文件说明)
- [快速开始](#快速开始)
- [数学原理](#数学原理)
  - [1. 回归树的结构](#1-回归树的结构)
  - [2. 叶节点为什么取均值](#2-叶节点为什么取均值)
  - [3. 如何选择最佳切分](#3-如何选择最佳切分)
  - [4. 预剪枝：tolS 与 tolN](#4-预剪枝tols-与-toln)
  - [5. 后剪枝](#5-后剪枝)
  - [6. 模型树](#6-模型树)
  - [7. 预测](#7-预测)
  - [8. 评估指标：R 与 R²](#8-评估指标r-与-r)
- [实验结果](#实验结果)
- [相对原书代码的修改](#相对原书代码的修改)

## 文件说明

| 文件 | 说明 |
|---|---|
| `regTrees.py` | 本章全部算法：`createTree`、`chooseBestSplit`、`prune`、`modelLeaf`、`modelErr`、`createForeCast` 等 |
| `regTree_plot.py` | 建回归树并画出拟合结果与树结构，可在命令行指定数据文件、`tolS`、`tolN` |
| `regTree_prune_plot.py` | `ex2.txt` 上以 `ops=(0, 1)` 建树，再用 `ex2test.txt` 后剪枝，对比剪枝前后 |
| `modelTree_plot.py` | `exp2.txt` 上建模型树，并与回归树、普通线性回归对比 |
| `bikeSpeedVsIq_compare_plot.py` | bikeSpeedVsIq 训练集建树，在测试集上比较回归树、模型树与线性回归 |
| `treeExplore.py` | Tkinter GUI：调整 `tolS`、`tolN`，切换回归树与模型树，实时重绘 `sine.txt` 的拟合曲线 |
| `Ch09.ipynb` | 本章的 Jupyter Notebook |
| `*.txt` | 数据集：每行用制表符分隔，最后一列是目标值 |
| `*.png` | 各脚本生成的图片 |

## 快速开始

```bash
pip install -r requirements.txt

python regTree_plot.py                    # ex00.txt，默认 ops=(1, 4)
python regTree_plot.py ex0.txt            # ex0.txt
python regTree_plot.py ex00.txt 0.1 4     # tolS=0.1, tolN=4，叶节点更多
python regTree_prune_plot.py              # 后剪枝前后对比
python modelTree_plot.py                  # 模型树
python bikeSpeedVsIq_compare_plot.py      # 回归树 vs 模型树
python treeExplore.py                     # 交互式 GUI
```

所有脚本都会按脚本所在目录查找数据文件，可以从任意目录运行。

## 数学原理

记号：节点上的数据集 $`D`$ 包含 $`m`$ 个样本 $`(x_i, y_i)`$ ，每个样本有 $`n`$ 个特征， $`x_{ij}`$ 是第 $`i`$ 个样本的第 $`j`$ 个特征。

### 1. 回归树的结构

回归树把特征空间切分成若干个互不重叠的区域 $`R_1,\dots,R_K`$ ，每个区域对应一个叶节点，在区域内用一个常数 $`c_k`$ 作预测：

```math
f(x)=\sum_{k=1}^{K}c_k\,\mathbb 1(x\in R_k)
```

每次切分只看一个特征 $`j`$ 和一个阈值 $`v`$ ，把数据分成两部分：

```math
L(j,v)=\lbrace x\mid x_j>v\rbrace,\qquad R(j,v)=\lbrace x\mid x_j\le v\rbrace
```

对应代码 `binSplitDataSet`。注意书中代码把 **大于** 阈值的一侧记为 `left`。

`createTree` 返回嵌套字典：内部节点是 `{'spInd': 特征列号, 'spVal': 阈值, 'left': 子树, 'right': 子树}`，叶节点是预测值本身。

### 2. 叶节点为什么取均值

在一个叶节点内，选择常数 $`c`$ 使平方误差最小：

```math
\min_c\sum_{i}(y_i-c)^2
```

对 $`c`$ 求导并令导数为 0：

```math
-2\sum_i(y_i-c)=0\quad\Rightarrow\quad c=\frac1m\sum_iy_i=\bar y
```

所以叶节点的最优预测值就是样本均值，对应 `regLeaf`。此时的最小误差是：

```math
\sum_i(y_i-\bar y)^2=m\cdot\mathrm{Var}(y)
```

这正是 `regErr` 的计算方式：`var(y) * m`。

### 3. 如何选择最佳切分

`chooseBestSplit` 遍历所有特征 $`j`$ 和该特征出现过的所有取值 $`v`$ ，选出切分后两部分误差之和最小的组合：

```math
(j^*,v^*)=\arg\min_{j,v}\Big[\sum_{x_i\in L(j,v)}(y_i-\bar y_L)^2+\sum_{x_i\in R(j,v)}(y_i-\bar y_R)^2\Big]
```

这是一种**贪心**策略：每一步只找当前最好的切分，不考虑之后的切分。找到全局最优的树是 NP 难问题，所以 CART 使用这种递归的贪心方法。

例如，数据 $`x=[1,2,3,10,11,12]`$ 、 $`y=[1.0,1.2,0.8,5.0,5.2,4.8]`$ ：不切分时误差为 24.16；按 $`x>3`$ 切分后，两部分误差都是 0.08，总误差 0.16。这是所有切分中最小的，所以选择 $`x>3`$ 。

### 4. 预剪枝：tolS 与 tolN

`createTree` 的参数 `ops=(tolS, tolN)` 控制何时停止切分：

- **`tolS`**：切分必须让误差至少下降 `tolS`，即 $`S-S_{\text{best}}\ge\text{tolS}`$ ，否则不切分。
- **`tolN`**：切分后的每一部分至少要有 `tolN` 个样本。

出现以下任一情况时，当前节点成为叶节点：

1. 节点内所有 $`y`$ 都相同；
2. 最佳切分带来的误差下降小于 `tolS`；
3. 没有任何切分能满足 `tolN`。

`tolS` 与 `tolN` 越小，树越深、越复杂，越容易过拟合。

注意 `tolS` 对 $`y`$ 的量纲非常敏感：把 $`y`$ 乘以 100，误差会扩大 10000 倍，原来的 `tolS` 就显得非常小。这也是需要后剪枝的原因之一。

### 5. 后剪枝

后剪枝先生成一棵足够大的树，再用**测试集**自底向上检查是否需要合并叶节点。`prune` 的规则是：

对每个左右孩子都是叶节点的内部节点，比较测试集上两种情况的误差：

```math
E_{\text{不合并}}=\sum_{i\in L}(y_i-c_L)^2+\sum_{i\in R}(y_i-c_R)^2,\qquad
E_{\text{合并}}=\sum_{i\in L\cup R}\Big(y_i-\frac{c_L+c_R}{2}\Big)^2
```

如果 $`E_{\text{合并}}<E_{\text{不合并}}`$ ，就把两个叶节点合并成一个，预测值取两者的平均。

如果某个子树没有分到任何测试样本，`prune` 会调用 `getMean`，把整棵子树直接合并成一个均值。

后剪枝本质上是用测试集估计**泛化误差**：在训练集上更细的切分总能降低误差，但只有在测试集上也能降低误差的切分才值得保留。

### 6. 模型树

模型树的叶节点不再是常数，而是一个线性模型：

```math
f(x)=x^Tw_k,\qquad x\in R_k
```

在每个叶节点上，用普通最小二乘求系数。`linearSolve` 在特征前加一列常数 1 作截距：

```math
w=(X^TX)^{-1}X^Ty
```

`modelLeaf` 返回这组系数 $`w`$ ，`modelErr` 返回该线性模型的残差平方和：

```math
\sum_i(y_i-x_i^Tw)^2
```

只要把 `createTree` 的 `leafType`、`errType` 换成 `modelLeaf`、`modelErr`，同一套切分算法就能生成模型树：

```python
createTree(data, modelLeaf, modelErr, ops=(1, 10))
```

**为什么模型树更适合分段线性数据？** 回归树在一个区间内只能用常数，要拟合一条斜线就需要很多台阶；模型树每个叶节点就是一条直线，只需在斜率改变的位置切分。

**注意**：如果叶节点样本太少，或特征线性相关， $`X^TX`$ 会不可逆，`linearSolve` 会报错。这时需要增大 `tolN`。

### 7. 预测

`treeForeCast` 从根节点开始：取出样本的第 `spInd` 个特征，大于 `spVal` 走 `left`，否则走 `right`，直到叶节点。

- 回归树：叶节点值就是预测值（`regTreeEval`）。
- 模型树：用叶节点的系数计算 $`\hat y=[1,x]\,w`$ （`modelTreeEval`）。

`createForeCast` 对测试集中的每个样本调用一次 `treeForeCast`。

### 8. 评估指标：R 与 R²

**相关系数 R**：书中用 `corrcoef(yHat, y)` 评估预测效果：

```math
R=\frac{\sum_i(\hat y_i-\bar{\hat y})(y_i-\bar y)}{\sqrt{\sum_i(\hat y_i-\bar{\hat y})^2}\;\sqrt{\sum_i(y_i-\bar y)^2}}
```

R 衡量预测值与真实值是否一起变大、一起变小，取值范围为 $`[-1,1]`$ ，越接近 1 越好。

但 R 不关心整体偏差或缩放：预测值整体加 100，或整体乘以 2，R 都不变。所以还需要同时看 MSE 等误差指标。

**决定系数 R²**：

```math
R^2=1-\frac{\sum_i(y_i-\hat y_i)^2}{\sum_i(y_i-\bar y)^2}
```

- 分子是模型的残差平方和；
- 分母是“对所有样本都预测平均值”时的误差，也就是 $`y`$ 的总波动。

$`R^2`$ 表示模型比“只猜平均值”减少了多少比例的误差。 $`R^2=1`$ 表示完全预测正确； $`R^2=0`$ 表示和只猜平均值一样；在测试集上 $`R^2`$ 可能为负，说明模型还不如只猜平均值。

## 实验结果

### 回归树：ex00.txt 与 ex0.txt

![ex00 回归树](regTree_ex00.png)

`ex00.txt` 明显分成两段，`ops=(1, 4)` 时只切分一次：`x0 > 0.48813` 时预测 1.0181，否则预测 -0.0447。

![ex0 回归树](regTree_ex0.png)

`ex0.txt` 的第 0 列全是常数 1.0，不能把样本区分开，所以每个节点都选择第 1 列切分（`spInd = 1`）。生成的树有 5 个叶节点，形成 5 级阶梯。

### tolS 对树大小的影响（ex00.txt，tolN = 4）

| tolS | 1 | 0.3 | 0.15 | 0.1 | 0.05 | 0.01 | 0 |
|---|---|---|---|---|---|---|---|
| 叶节点数 | 2 | 3 | 6 | 11 | 24 | 35 | 40 |
| 树深度 | 1 | 2 | 3 | 7 | 9 | 11 | 12 |
| 训练集 MSE | 0.0418 | 0.0401 | 0.0376 | 0.0338 | 0.0269 | 0.0244 | 0.0243 |

![tolS=0.1 时的回归树](regTree_ex00_tolS0.1_tolN4.png)

`tolS` 降到 0.1 后，新增的切分都出现在两段数据内部，主要是在拟合噪声：训练误差下降，但这是过拟合。

### 后剪枝（ex2.txt → ex2test.txt）

![后剪枝前后对比](regTree_prune_ex2.png)

| | 叶节点数 | 深度 | 训练集 MSE | 测试集 MSE |
|---|---|---|---|---|
| 剪枝前（`ops=(0, 1)`） | 200 | 25 | 0.00 | 688.6 |
| 剪枝后 | 141 | 23 | 50.6 | **561.1** |

`ops=(0, 1)` 让每个训练样本都成为一个叶节点，完全记住了训练数据。剪枝后训练误差上升，但测试误差下降约 19%。

剪枝后仍有 141 个叶节点，说明只靠后剪枝不够彻底，通常需要和预剪枝一起使用。

### 模型树（exp2.txt，ops = (1, 10)）

![模型树](modelTree_exp2.png)

模型树只在 `x = 0.2855` 处切分一次：

| 区间 | 叶节点中的线性模型 |
|---|---|
| x ≤ 0.2855 | y = 3.4688 + 1.1852 x |
| x > 0.2855 | y = 0.0017 + 11.9648 x |

| 方法 | 叶节点数 | 训练集 MSE | R |
|---|---|---|---|
| **模型树** | **2** | **0.0095** | **0.9994** |
| 回归树 | 13 | 0.0329 | 0.9978 |
| 普通线性回归 | — | 0.3994 | 0.9735 |

### 回归树 vs 模型树（bikeSpeedVsIq，ops = (1, 20)）

![bikeSpeedVsIq 对比](bikeSpeedVsIq_compare.png)

在训练集上建树，在测试集上调用 `createForeCast`：

| 方法 | 叶节点数 | 测试集 R | 测试集 MSE |
|---|---|---|---|
| **模型树** | 7 | **0.9760** | **108.3** |
| 回归树 | 7 | 0.9641 | 165.9 |
| 普通线性回归 | — | 0.9435 | 253.6 |

R 值与书中结果一致。两种树的叶节点数相同，但模型树在每个区间内能跟随数据的趋势，测试误差比回归树低约 35%。回归树的预测值只能取 7 个固定值，所以右图中绿色点排成 7 条水平带。

### 交互式 GUI

运行 `python treeExplore.py` 会打开 Tkinter 窗口：修改 `tolN`、`tolS` 后点击 ReDraw，可以实时看到 `sine.txt` 上拟合曲线的变化；勾选 Model Tree 则切换到模型树。

## 相对原书代码的修改

- **NumPy 2.x 兼容**：`numpy.mat` 已移除，在 `regTrees.py` 和 `treeExplore.py` 中改用 `asmatrix`。
- **模型树预测**：NumPy 2.x 中 `float()` 不能直接转换 1×1 矩阵，`modelTreeEval` 改用 `.item()`。
- **treeExplore.py**：
  - matplotlib 3.x 删除了 `FigureCanvasTkAgg.show()`，改用 `canvas.draw()`；
  - `sine.txt` 改为按脚本所在目录查找；
  - 用 `.min()`、`.max()` 代替内置 `min`、`max` 处理矩阵；
  - 绘图前把预测结果从 `numpy.matrix` 转成一维数组。

## 参考

- Peter Harrington，《机器学习实战》（*Machine Learning in Action*），第 9 章
- Breiman, Friedman, Olshen & Stone (1984). *Classification and Regression Trees*
- Quinlan (1992). *Learning with Continuous Classes*（模型树 M5）
