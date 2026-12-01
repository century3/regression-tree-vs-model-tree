"""用 ex2.txt 以 ops=(0, 1) 建回归树，再用 ex2test.txt 调用 prune 后剪枝，对比剪枝前后的拟合效果。"""
import copy
import io
import os
import contextlib

import numpy as np
import matplotlib.pyplot as plt

import regTrees

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False

HERE = os.path.dirname(os.path.abspath(__file__))
OPS = (0, 1)

train = regTrees.mat(regTrees.loadDataSet(os.path.join(HERE, 'ex2.txt')))
test = regTrees.mat(regTrees.loadDataSet(os.path.join(HERE, 'ex2test.txt')))

tree = regTrees.createTree(train, ops=OPS)
before = copy.deepcopy(tree)          # prune 会原地修改 tree，先保留一份剪枝前的树
buf = io.StringIO()
with contextlib.redirect_stdout(buf):  # prune 每合并一次打印一行 "merging"
    after = regTrees.prune(tree, test)
n_merge = buf.getvalue().count('merging')


def count_leaves(t):
    return count_leaves(t['left']) + count_leaves(t['right']) if regTrees.isTree(t) else 1


def depth(t):
    return 1 + max(depth(t['left']), depth(t['right'])) if regTrees.isTree(t) else 0


def leaves(t, lo, hi):
    """每个叶节点覆盖的 x 区间和预测值（特征值 > spVal 走 left）。"""
    if not regTrees.isTree(t):
        return [(lo, hi, float(t))]
    v = t['spVal']
    return leaves(t['right'], lo, min(v, hi)) + leaves(t['left'], max(v, lo), hi)


def mse(t, data):
    yHat = regTrees.createForeCast(t, data[:, 0].tolist())
    return float(np.mean(np.power(data[:, -1] - yHat, 2)))


stats = {}
for name, t in [('剪枝前', before), ('剪枝后', after)]:
    stats[name] = dict(leaves=count_leaves(t), depth=depth(t), train=mse(t, train), test=mse(t, test))
    print('%s: 叶节点 %3d, 深度 %2d, 训练集 MSE %7.2f, 测试集 MSE %7.2f'
          % (name, stats[name]['leaves'], stats[name]['depth'], stats[name]['train'], stats[name]['test']))
print('prune 共合并 %d 次' % n_merge)

xlo = min(train[:, 0].min(), test[:, 0].min())
xhi = max(train[:, 0].max(), test[:, 0].max())

fig = plt.figure(figsize=(17, 10))
gs = fig.add_gridspec(2, 3, height_ratios=[1.25, 1])
for col, (name, t) in enumerate([('剪枝前', before), ('剪枝后', after)]):
    ax = fig.add_subplot(gs[0, col])
    ax.scatter(train[:, 0].A1, train[:, 1].A1, s=10, c='#1f77b4', alpha=0.6, label='训练集 ex2.txt')
    ax.scatter(test[:, 0].A1, test[:, 1].A1, s=10, c='#ff7f0e', alpha=0.6, marker='^', label='测试集 ex2test.txt')
    for i, (lo, hi, val) in enumerate(leaves(t, xlo, xhi)):
        ax.hlines(val, lo, hi, colors='r', lw=1.2, label='回归树预测' if i == 0 else None)
    s = stats[name]
    ax.set_title('%s：%d 个叶节点，深度 %d\n训练集 MSE = %.2f，测试集 MSE = %.2f'
                 % (name, s['leaves'], s['depth'], s['train'], s['test']), fontsize=12)
    ax.set_xlabel('x')
    ax.set_ylabel('y')
    ax.legend(loc='upper left', fontsize=9)

# 局部放大：同一段区间内剪枝前后的预测线
axz = fig.add_subplot(gs[0, 2])
zlo, zhi = 0.0, 0.25
for D, c, m, lab in [(train, '#1f77b4', 'o', '训练集'), (test, '#ff7f0e', '^', '测试集')]:
    mask = (D[:, 0].A1 >= zlo) & (D[:, 0].A1 <= zhi)
    axz.scatter(D[mask, 0].A1, D[mask, 1].A1, s=18, c=c, marker=m, alpha=0.7, label=lab)
for t, c, lw, lab in [(before, 'gray', 1.0, '剪枝前'), (after, 'r', 2.0, '剪枝后')]:
    segs = [(max(lo, zlo), min(hi, zhi), v) for lo, hi, v in leaves(t, xlo, xhi) if hi > zlo and lo < zhi]
    for i, (lo, hi, v) in enumerate(segs):
        axz.hlines(v, lo, hi, colors=c, lw=lw, label=lab if i == 0 else None)
axz.set_xlim(zlo, zhi)
axz.set_title('局部放大 x ∈ [%.2f, %.2f]：剪枝把相邻叶节点合并' % (zlo, zhi), fontsize=12)
axz.set_xlabel('x')
axz.legend(loc='upper left', fontsize=9)

# 下方：数量对比
names = list(stats)
axb = fig.add_subplot(gs[1, 0])
bars = axb.bar(names, [stats[n]['leaves'] for n in names], color=['gray', 'r'], width=0.5)
axb.bar_label(bars, fontsize=11)
axb.set_title('叶节点数（prune 合并 %d 次）' % n_merge, fontsize=12)

axe = fig.add_subplot(gs[1, 1:])
w = 0.35
idx = np.arange(2)
b1 = axe.bar(idx - w / 2, [stats[n]['train'] for n in names], w, label='训练集 MSE', color='#1f77b4')
b2 = axe.bar(idx + w / 2, [stats[n]['test'] for n in names], w, label='测试集 MSE', color='#ff7f0e')
axe.bar_label(b1, fmt='%.1f', fontsize=11)
axe.bar_label(b2, fmt='%.1f', fontsize=11)
axe.set_xticks(idx, names)
axe.set_title('剪枝后训练误差上升，测试误差下降', fontsize=12)
axe.legend()

fig.suptitle('回归树后剪枝：createTree(ex2.txt, ops=%s) → prune(tree, ex2test.txt)' % (OPS,), fontsize=15)
fig.tight_layout()
out = os.path.join(HERE, 'regTree_prune_ex2.png')
fig.savefig(out, dpi=100)
print('图片已保存:', out)
plt.show()
