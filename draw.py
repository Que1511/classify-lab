# -*- coding: utf-8 -*-
# 画图（只画图，不调用 plt.show()）
import numpy as np
from matplotlib import pyplot as plt


# 函数9：画迭代轮数与损失函数的关系图（与实验八相同）
# 输入：loss_list，Logistic_Regression() 返回的损失列表
# 输出：无
def draw_loss(loss_list):
    iters = np.arange(1, len(loss_list) + 1)
    plt.plot(iters, loss_list, color='steelblue', linewidth=1.5)
    plt.xlabel('迭代轮数')
    plt.ylabel('损失函数值')
    plt.grid(alpha=0.3)


# 函数10：画散点和多条分类线
# 输入：x，特征，形状 (m, 2)；y，标签，形状 (m,)；
#       w_list，多组参数，每组是 [w0, w1, w2]；label_list，每条分类线的图例文字
# 输出：无
def draw_lines(x, y, w_list, label_list):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float).ravel()

    # 先画散点：不疲劳、疲劳用不同颜色和形状区分
    plt.scatter(x[y == 0, 0], x[y == 0, 1], c='steelblue', marker='o', s=28,
                alpha=0.8, label='不疲劳（0）')
    plt.scatter(x[y == 1, 0], x[y == 1, 1], c='tomato', marker='^', s=28,
                alpha=0.8, label='疲劳（1）')

    # 再画分类线：w0 + w1*x1 + w2*x2 = 0  =>  x2 = -(w0 + w1*x1) / w2
    x1 = np.linspace(0, 9, 200)
    for w, label in zip(w_list, label_list):
        w0, w1, w2 = w
        x2 = -(w0 + w1 * x1) / w2
        plt.plot(x1, x2, linewidth=1.8, label=label)

    plt.xlabel('连续驾驶时长 x1（小时）')
    plt.ylabel('昨晚睡眠时长 x2（小时）')
    plt.xlim(0, 9)
    plt.legend(fontsize=9)
    plt.grid(alpha=0.3)
