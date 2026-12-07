# -*- coding: utf-8 -*-
# 手写逻辑回归（参照 PPT【例8.4】）
# 函数 1～4 与实验八相同，可以直接使用实验八中写好的代码
import numpy as np


# 函数1：定义 Sigmoid 函数
# 输入：z，一个数或 numpy 数组
# 输出：与 z 形状相同的结果，取值在 0～1 之间
def sigmoid(z):
    z = np.asarray(z, dtype=float)
    return 1.0 / (1.0 + np.exp(-z))


# 函数2：定义对数损失函数
# 输入：h，sigmoid 的结果，形状 (m,)；y，真实标签，形状 (m,)
# 输出：损失值（一个数）
def loss(h, y):
    h = np.asarray(h, dtype=float)
    y = np.asarray(y, dtype=float)
    m = len(y)
    # 加一个很小的数，避免 log(0) 报错
    eps = 1e-12
    h = np.clip(h, eps, 1 - eps)
    return np.sum(-y * np.log(h) - (1 - y) * np.log(1 - h)) / m


# 函数3：用矩阵计算梯度
# 输入：X，第一列全为 1 的特征矩阵，形状 (m, 3)；h，形状 (m,)；y，形状 (m,)
# 输出：梯度，形状 (3,)
def gradient(X, h, y):
    m = len(y)
    return np.dot(X.T, h - y) / m


# 函数4：逻辑回归过程
# 输入：x，特征，形状 (m, 2)；y，标签，形状 (m,)；lr，学习率；num_iter，最多迭代轮数；threshold，收敛阈值
# 输出：loss_list，每一轮的损失；w，训练好的参数 [w0, w1, w2]
def Logistic_Regression(x, y, lr, num_iter, threshold):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float).ravel()
    m, n = x.shape

    # 在 x 前加一列 1，得到 X，形状 (m, 3)
    X = np.concatenate((np.ones((m, 1)), x), axis=1)
    w = np.zeros(n + 1)          # 参数初始化为 0

    loss_list = []
    last_loss = None

    for i in range(num_iter):
        h = sigmoid(np.dot(X, w))          # 当前参数下的预测概率
        g = gradient(X, h, y)              # 梯度
        w = w - lr * g                     # 更新参数
        h = sigmoid(np.dot(X, w))          # 用新的 w 重新计算概率
        cur_loss = loss(h, y)              # 用新的 w 计算损失
        loss_list.append(cur_loss)

        # 相邻两轮损失之差的绝对值小于阈值就停止
        if last_loss is not None and abs(cur_loss - last_loss) < threshold:
            break
        last_loss = cur_loss

    return loss_list, w


# 函数5：用训练好的参数 w 预测类别
# 输入：x，特征，形状 (m, 2)（不含 1 那一列）；w，参数 [w0, w1, w2]
# 输出：预测的类别，numpy 数组，形状 (m,)，疲劳概率 >= 0.5 为 1，否则为 0
def predict(x, w):
    x = np.asarray(x, dtype=float)
    w = np.asarray(w, dtype=float)
    m = x.shape[0]
    X = np.concatenate((np.ones((m, 1)), x), axis=1)
    p = sigmoid(np.dot(X, w))
    return (p >= 0.5).astype(int)
