import numpy as np
from sklearn.metrics import average_precision_score


def calculate_mAP(y_true, y_scores):
    """
    y_true: [N, 20] 真实标签 (0 或 1)
    y_scores: [N, 20] 模型输出概率 (Sigmoid后)
    """
    y_true = np.array(y_true)
    y_scores = np.array(y_scores)

    aps = []
    # 循环计算 20 个类别的 AP
    for i in range(y_true.shape[1]):
        # 如果这个类别在验证集中至少出现一次
        if np.sum(y_true[:, i]) > 0:
            ap = average_precision_score(y_true[:, i], y_scores[:, i])
            aps.append(ap)

    # 取所有类别的平均值即为 mAP
    return np.mean(aps) if aps else 0.0