"""用 modelLeaf / modelErr 和 ops=(1, 10) 在 exp2.txt 上构建模型树，并与回归树、普通线性回归对比。"""
import os

import numpy as np
import matplotlib.pyplot as plt

import regTrees

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False

HERE = os.path.dirname(os.path.abspath(__file__))
OPS = (1, 10)

data = regTrees.mat(regTrees.loadDataSet(os.path.join(HERE, 'exp2.txt')))
x = data[:, 0].A1
y = data[:, 1].A1
X = data[:, 0].tolist()

modelTree = regTrees.createTree(data, regTrees.modelLeaf, regTrees.modelErr, OPS)
regTree = regTrees.createTree(data, ops=OPS)
print('模型树:', modelTree)


def leaves(t, lo, hi):
    """每个叶节点覆盖的 x 区间和叶节点内容（特征值 > spVal 走 left）。"""
    if not regTrees.isTree(t):
        return [(lo, hi, t)]
    v = t['spVal']
    return leaves(t['right'], lo, v) + leaves(t['left'], v, hi)


def count_leaves(t):
    return count_leaves(t['left']) + count_leaves(t['right']) if regTrees.isTree(t) else 1


def scores(yHat):
    yHat = np.asarray(yHat).ravel()
    return np.mean((y - yHat) ** 2), np.corrcoef(yHat, y)[0, 1]


yModel = regTrees.createForeCast(modelTree, X, regTrees.modelTreeEval)
yReg = regTrees.createForeCast(regTree, X, regTrees.regTreeEval)
ws, Xl, _ = regTrees.linearSolve(data)      # 普通线性回归 y = w0 + w1 x
yLin = Xl * ws
results = [('模型树', count_leaves(modelTree), *scores(yModel)),
           ('回归树', count_leaves(regTree), *scores(yReg)),
           ('普通线性回归', 1, *scores(yLin))]
for name, n, mse, r in results:
    print('%-6s 叶节点 %2d  MSE = %.4f  相关系数 R = %.6f' % (name, n, mse, r))

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6.5), gridspec_kw=dict(width_ratios=[1.3, 1]))

# 左图：模型树的分段线性拟合
ax1.scatter(x, y, s=12, c='#1f77b4', alpha=0.6, label='exp2.txt 数据')
colors = ['#d62728', '#2ca02c', '#9467bd', '#ff7f0e', '#8c564b']
segs = leaves(modelTree, x.min(), x.max())
for i, (lo, hi, w) in enumerate(segs):
    w0, w1 = float(w[0, 0]), float(w[1, 0])
    xs = np.array([lo, hi])
    ax1.plot(xs, w0 + w1 * xs, color=colors[i % len(colors)], lw=3,
             label='叶节点 %d：y = %.4f + %.4f x  (x ∈ [%.3f, %.3f])' % (i + 1, w0, w1, lo, hi))
for lo, _, _ in segs[1:]:
    ax1.axvline(lo, color='gray', ls='--', lw=1)
    ax1.text(lo, 0.97, ' 切分点 x = %.4f' % lo, va='top', color='gray', fontsize=10,
             transform=ax1.get_xaxis_transform())
ax1.set_xlabel('x')
ax1.set_ylabel('y')
ax1.set_title('模型树：每个叶节点是一条直线（leafType=modelLeaf, errType=modelErr, ops=%s）' % (OPS,),
              fontsize=11)
ax1.legend(loc='lower right', fontsize=9.5)

# 右图：与回归树、普通线性回归对比
order = np.argsort(x)
ax2.scatter(x, y, s=10, c='lightgray', edgecolors='gray', linewidths=0.3, label='数据')
ax2.plot(x[order], np.asarray(yModel).ravel()[order], 'r', lw=2.5, label='模型树')
ax2.plot(x[order], np.asarray(yReg).ravel()[order], color='#2ca02c', lw=1.5, drawstyle='steps-post',
         label='回归树（叶节点为常数）')
ax2.plot(x[order], np.asarray(yLin).ravel()[order], 'k--', lw=1.5, label='普通线性回归')
txt = '\n'.join('%s：叶节点 %d，MSE = %.3f，R = %.4f' % r for r in results)
ax2.text(0.98, 0.03, txt, transform=ax2.transAxes, ha='right', va='bottom', fontsize=10,
         bbox=dict(fc='white', ec='gray', alpha=0.9))
ax2.set_xlabel('x')
ax2.set_ylabel('y')
ax2.set_title('三种方法对比（ops=%s）' % (OPS,), fontsize=12)
ax2.legend(loc='upper left', fontsize=9.5)

fig.suptitle('createTree(exp2.txt, modelLeaf, modelErr, %s) 生成的模型树' % (OPS,), fontsize=14)
fig.tight_layout()
out = os.path.join(HERE, 'modelTree_exp2.png')
fig.savefig(out, dpi=105)
print('图片已保存:', out)
plt.show()
