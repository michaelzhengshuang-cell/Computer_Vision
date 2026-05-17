import torch
from tqdm import tqdm
import numpy as np
from sklearn.metrics import average_precision_score

from config import Config
from dataset_voc import get_dataloader
from model import get_model


def evaluate_detailed():
    device = torch.device(Config.DEVICE)

    # 1. 加载数据和模型
    val_loader = get_dataloader('val')
    model = get_model()

    # 加载练好的权重
    model_path = f"{Config.CHECKPOINT_DIR}/best_model.pth"
    if not os.path.exists(model_path):
        print("错误：找不到模型权重文件！")
        return
    model.load_state_dict(torch.load(model_path))
    model.eval()

    all_labels = []
    all_preds = []

    print("开始详细评估...")
    with torch.no_grad():
        for imgs, labels in tqdm(val_loader):
            imgs = imgs.to(device)
            outputs = torch.sigmoid(model(imgs))
            all_labels.append(labels.cpu())
            all_preds.append(outputs.cpu())

    y_true = torch.cat(all_labels).numpy()
    y_scores = torch.cat(all_preds).numpy()

    # 2. 计算每个类别的 AP
    print("\n--- 各类别评估结果 ---")
    aps = []
    for i, class_name in enumerate(Config.CLASSES):
        if np.sum(y_true[:, i]) > 0:
            ap = average_precision_score(y_true[:, i], y_scores[:, i])
            aps.append(ap)
            print(f"{class_name.ljust(15)}: AP = {ap:.4f}")

    mAP = np.mean(aps)
    print("-" * 30)
    print(f"最终平均指标 mAP: {mAP:.4f}")

    return mAP


if __name__ == "__main__":
    import os

    evaluate_detailed()