"""bikeSpeedVsIq 数据：用 ops=(1, 20) 分别建回归树和模型树，在测试集上比较预测效果。"""
import os

import numpy as np
import matplotlib.pyplot as plt

import regTrees

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False

HERE = os.path.dirname(os.path.abspath(__file__))
OPS = (1, 20)

trainMat = regTrees.mat(regTrees.loadDataSet(os.path.join(HERE, 'bikeSpeedVsIq_train.txt')))
testMat = regTrees.mat(regTrees.loadDataSet(os.path.join(HERE, 'bikeSpeedVsIq_test.txt')))

regTree = regTrees.createTree(trainMat, ops=OPS)
modelTree = regTrees.createTree(trainMat, regTrees.modelLeaf, regTrees.modelErr, OPS)
ws, _, _ = regTrees.linearSolve(trainMat)

xTest = testMat[:, 0]
yTest = testMat[:, 1].A1
preds = {
    '回归树': regTrees.createForeCast(regTree, xTest).A1,
    '模型树': regTrees.createForeCast(modelTree, xTest, regTrees.modelTreeEval).A1,
    '普通线性回归': (float(ws[0, 0]) + float(ws[1, 0]) * xTest).A1,
}
COLORS = {'回归树': '#2ca02c', '模型树': '#d62728', '普通线性回归': 'black'}


def leaves(t, lo, hi):
    """每个叶节点覆盖的 x 区间和叶节点内容（特征值 > spVal 走 left）。"""
    if not regTrees.isTree(t):
        return [(lo, hi, t)]
    v = t['spVal']
    return leaves(t['right'], lo, v) + leaves(t['left'], v, hi)


def count_leaves(t):
    return count_leaves(t['left']) + count_leaves(t['right']) if regTrees.isTree(t) else 1


stats = {}
for name, yHat in preds.items():
    r = np.corrcoef(yHat, yTest)[0, 1]
    mse = np.mean((yHat - yTest) ** 2)
    stats[name] = (r, mse)
    print('%-6s 测试集 R = %.6f, MSE = %.2f' % (name, r, mse))

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6.8), gridspec_kw=dict(width_ratios=[1.35, 1]))

# 左图：两种树的拟合曲线
ax1.scatter(trainMat[:, 0].A1, trainMat[:, 1].A1, s=14, c='#1f77b4', alpha=0.45, label='训练集')
ax1.scatter(xTest.A1, yTest, s=14, c='#ff7f0e', alpha=0.45, marker='^', label='测试集')
lo = min(trainMat[:, 0].min(), xTest.min())
hi = max(trainMat[:, 0].max(), xTest.max())
for i, (a, b, v) in enumerate(leaves(regTree, lo, hi)):
    ax1.hlines(float(v), a, b, colors=COLORS['回归树'], lw=2.5,
               label='回归树（%d 个叶节点，叶节点为常数）' % count_leaves(regTree) if i == 0 else None)
for i, (a, b, w) in enumerate(leaves(modelTree, lo, hi)):
    xs = np.array([a, b])
    ax1.plot(xs, float(w[0, 0]) + float(w[1, 0]) * xs, color=COLORS['模型树'], lw=2.5,
             label='模型树（%d 个叶节点，叶节点为直线）' % count_leaves(modelTree) if i == 0 else None)
for a, _, _ in leaves(regTree, lo, hi)[1:]:
    ax1.axvline(a, color=COLORS['回归树'], ls=':', lw=0.8)
for a, _, _ in leaves(modelTree, lo, hi)[1:]:
    ax1.axvline(a, color=COLORS['模型树'], ls='--', lw=1)
xs = np.array([lo, hi])
ax1.plot(xs, float(ws[0, 0]) + float(ws[1, 0]) * xs, 'k--', lw=1.2, label='普通线性回归')
ax1.set_xlabel('x（特征，第 0 列）')
ax1.set_ylabel('y（目标值，第 1 列）')
ax1.set_title('在训练集上建模（ops = %s）：虚线为模型树切分点，点线为回归树切分点' % (OPS,), fontsize=11)
ax1.legend(loc='upper left', fontsize=9.5)

# 右图：测试集上预测值 vs 真实值
ymin, ymax = yTest.min() - 5, yTest.max() + 5
ax2.plot([ymin, ymax], [ymin, ymax], color='gray', lw=1, label='理想情况：预测值 = 真实值')
for name, marker in [('普通线性回归', 'x'), ('回归树', 's'), ('模型树', 'o')]:
    r, mse = stats[name]
    ax2.scatter(yTest, preds[name], s=16, marker=marker, alpha=0.6,
                c=COLORS[name] if name != '普通线性回归' else 'gray',
                label='%s：R = %.4f，MSE = %.1f' % (name, r, mse))
ax2.set_xlim(ymin, ymax)
ax2.set_ylim(ymin, ymax)
ax2.set_aspect('equal')
ax2.set_xlabel('测试集真实值')
ax2.set_ylabel('createForeCast 预测值')
ax2.set_title('测试集上的预测效果（越贴近对角线越好）', fontsize=12)
ax2.legend(loc='upper left', fontsize=9.5)

fig.suptitle('bikeSpeedVsIq：模型树 vs 回归树（测试集相关系数 %.4f vs %.4f）'
             % (stats['模型树'][0], stats['回归树'][0]), fontsize=14)
fig.tight_layout()
out = os.path.join(HERE, 'bikeSpeedVsIq_compare.png')
fig.savefig(out, dpi=105)
print('图片已保存:', out)
plt.show()
