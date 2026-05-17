import torch
import matplotlib.pyplot as plt
import numpy as np
import sys
import os
from sklearn.metrics import average_precision_score

sys.path.append('../src')
from config import Config
from model import get_model
from dataset_voc import get_dataloader


def run_deep_stats():
    device = torch.device(Config.DEVICE)
    model = get_model()
    model.load_state_dict(torch.load('../checkpoints/best_model.pth'))
    model.eval()

    val_loader = get_dataloader('val')
    all_labels, all_scores = [], []

    print("正在提取全量验证集特征并进行推理...")
    with torch.no_grad():
        for imgs, labels in val_loader:
            outputs = torch.sigmoid(model(imgs.to(device)))
            all_labels.append(labels)
            all_scores.append(outputs.cpu())

    y_true = torch.cat(all_labels).numpy()
    y_score = torch.cat(all_scores).numpy()

    # 1. 计算每个类别的 AP
    aps = []
    for i in range(Config.NUM_CLASSES):
        ap = average_precision_score(y_true[:, i], y_score[:, i])
        aps.append(ap)

    # 2. 绘图：类别性能分布 (核心深度分析图)
    plt.figure(figsize=(12, 6))
    indices = np.argsort(aps)[::-1]  # 降序排列
    sorted_aps = [aps[i] for i in indices]
    sorted_classes = [Config.CLASSES[i] for i in indices]

    colors = plt.cm.RdYlGn(np.linspace(1, 0, Config.NUM_CLASSES))
    bars = plt.bar(sorted_classes, sorted_aps, color=colors)
    plt.axhline(y=np.mean(aps), color='blue', linestyle='--', label=f'mAP: {np.mean(aps):.4f}')
    plt.xticks(rotation=45, ha='right')
    plt.title("Per-Class AP Performance Analysis (Sorted)")
    plt.ylabel("Average Precision (AP)")
    plt.legend()
    plt.tight_layout()
    plt.savefig('class_performance_bar.png')
    print("类别性能图已生成：class_performance_bar.png")


if __name__ == "__main__":
    run_deep_stats()