"""调用 regTrees.createTree 生成回归树，画出拟合结果和树结构。

用法: python regTree_plot.py [数据文件，默认 ex00.txt] [tolS，默认 1] [tolN，默认 4]
数据最后一列是 y，横轴使用最后一个特征列（ex0.txt 的第 0 列是常数 1.0）。
"""
import os
import sys

import numpy as np
import matplotlib.pyplot as plt

import regTrees

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False

HERE = os.path.dirname(os.path.abspath(__file__))
FILE = sys.argv[1] if len(sys.argv) > 1 else 'ex00.txt'
OPS = (float(sys.argv[2]) if len(sys.argv) > 2 else 1,   # (tolS, tolN)，默认值与 createTree 相同
       int(sys.argv[3]) if len(sys.argv) > 3 else 4)

data = regTrees.mat(regTrees.loadDataSet(os.path.join(HERE, FILE)))
tree = regTrees.createTree(data, ops=OPS)
print('回归树:', tree)

XCOL = data.shape[1] - 2
x = data[:, XCOL].A1
y = data[:, -1].A1


def predict(tree, row):
    """与 regTrees.treeForeCast 相同：特征值 > spVal 走 left，否则走 right。"""
    while regTrees.isTree(tree):
        tree = tree['left'] if row[tree['spInd']] > tree['spVal'] else tree['right']
    return float(tree)


def leaves(tree, lo, hi):
    """返回每个叶节点覆盖的 x 区间和预测值，用于画阶梯线（要求所有切分都在 XCOL 上）。"""
    if not regTrees.isTree(tree):
        return [(lo, hi, float(tree))]
    assert tree['spInd'] == XCOL, '树在其他特征上切分，无法画成一维阶梯线'
    v = tree['spVal']
    return leaves(tree['right'], lo, v) + leaves(tree['left'], v, hi)


def count_leaves(tree):
    if not regTrees.isTree(tree):
        return 1
    return count_leaves(tree['left']) + count_leaves(tree['right'])


def depth(tree):
    if not regTrees.isTree(tree):
        return 0
    return 1 + max(depth(tree['left']), depth(tree['right']))


def draw_tree(ax, tree, x0, x1, yy, dy):
    """在 [x0, x1] 宽度内画子树，按叶节点数分配左右宽度；返回节点中心坐标。"""
    cx = (x0 + x1) / 2
    if not regTrees.isTree(tree):
        ax.text(cx, yy, ('叶节点\nŷ = %.4f' if FEW else 'ŷ=\n%.3f') % float(tree), ha='center', va='center',
                fontsize=FS, bbox=dict(boxstyle='round,pad=0.5', fc='#e8f5e9', ec='#2e7d32'))
        return cx
    # 画图时把 "<= spVal"（right）放在左侧、"> spVal"（left）放在右侧，与 x 轴方向一致
    nl, nr = count_leaves(tree['right']), count_leaves(tree['left'])
    mid = x0 + (x1 - x0) * nl / (nl + nr)
    ax.text(cx, yy, ('x%d > %.5f ?' if FEW else 'x%d >\n%.4f') % (tree['spInd'], tree['spVal']), ha='center',
            va='center', fontsize=FS, bbox=dict(boxstyle='round,pad=0.5', fc='#e3f2fd', ec='#1565c0'))
    for sub, a, b, label in [(tree['right'], x0, mid, '否 (≤)'), (tree['left'], mid, x1, '是 (>)')]:
        child = draw_tree(ax, sub, a, b, yy - dy, dy)
        ax.annotate('', xy=(child, yy - dy + 0.12), xytext=(cx, yy - 0.12),
                    arrowprops=dict(arrowstyle='->', color='gray'))
        ax.text((cx + child) / 2, yy - dy / 2, label if FEW else label[0], ha='center', va='center',
                fontsize=FS - 1, color='dimgray', bbox=dict(fc='white', ec='none', pad=1))
    return cx


NLEAF = count_leaves(tree)
FEW = NLEAF <= 5          # 叶节点多时改为上下布局、缩小字号、省略部分标注
FS = 11 if FEW else 8
if FEW:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6), gridspec_kw=dict(width_ratios=[1.4, 1]))
else:
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(16, 13), gridspec_kw=dict(height_ratios=[1, 1.3]))

ax1.scatter(x, y, s=12, c='#1f77b4', alpha=0.7, label='%s 数据' % FILE)
for i, (lo, hi, val) in enumerate(leaves(tree, x.min(), x.max())):
    ax1.hlines(val, lo, hi, colors='r', lw=2.5, label='回归树预测（叶节点均值）' if i == 0 else None)
    if FEW:
        ax1.text((lo + hi) / 2, val + 0.12, 'ŷ = %.3f' % val, ha='center', color='r', fontsize=11,
                 bbox=dict(fc='white', ec='r', alpha=0.9, boxstyle='round,pad=0.2'), zorder=4)
for lo, hi, _ in leaves(tree, x.min(), x.max())[1:]:
    ax1.axvline(lo, color='gray', ls='--', lw=1)
    if FEW:
        ax1.text(lo, ax1.get_ylim()[0], ' x%d = %.4f' % (XCOL, lo), va='bottom', color='gray', fontsize=10)
ax1.set_xlabel('x%d' % XCOL)
ax1.set_ylabel('y')
ax1.set_title('回归树拟合 %s（ops = %s）' % (FILE, OPS))
ax1.legend(loc='upper left')

d = depth(tree)
ax2.set_xlim(0, 1)
ax2.set_ylim(-d - 0.6, 0.6)
ax2.axis('off')
draw_tree(ax2, tree, 0, 1, 0, 1)
ax2.set_title('树结构：共 %d 个叶节点，深度 %d' % (NLEAF, d))

mse = np.mean([(row[-1] - predict(tree, row)) ** 2 for row in data.A])
fig.suptitle('createTree(%s) 生成的回归树，训练集 MSE = %.4f' % (FILE, mse), fontsize=14)
fig.tight_layout()
suffix = '' if OPS == (1, 4) else '_tolS%g_tolN%d' % OPS
out = os.path.join(HERE, 'regTree_%s%s.png' % (os.path.splitext(FILE)[0], suffix))
fig.savefig(out, dpi=110)
print('训练集 MSE = %.4f' % mse)
print('图片已保存:', out)
plt.show()
