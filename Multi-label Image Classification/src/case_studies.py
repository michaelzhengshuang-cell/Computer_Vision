import torch
import matplotlib.pyplot as plt
import numpy as np
import sys
import os

sys.path.append('../src')
from config import Config
from model import get_model
from dataset_voc import get_dataloader


def generate_case_studies():
    device = torch.device(Config.DEVICE)
    model = get_model()
    model.load_state_dict(torch.load('../checkpoints/best_model.pth'))
    model.eval()

    val_loader = get_dataloader('val')
    images, labels = next(iter(val_loader))  # 获取一个批次进行采样

    with torch.no_grad():
        outputs = torch.sigmoid(model(images.to(device))).cpu()

    # 绘制 8 张核心案例（满足 5-10 张的要求）
    plt.figure(figsize=(20, 10))
    for i in range(8):
        img = images[i].permute(1, 2, 0).numpy()
        img = np.clip(img * [0.229, 0.224, 0.225] + [0.485, 0.456, 0.406], 0, 1)

        gt = [Config.CLASSES[j] for j, v in enumerate(labels[i]) if v > 0]
        pred = [Config.CLASSES[j] for j, v in enumerate(outputs[i]) if v > 0.5]

        plt.subplot(2, 4, i + 1)
        plt.imshow(img)
        title = f"GT: {', '.join(gt)}\nPred: {', '.join(pred)}"
        # 如果预测完全正确显示蓝色，否则显示红色
        color = 'blue' if set(gt) == set(pred) else 'red'
        plt.title(title, fontsize=9, color=color)
        plt.axis('off')

    plt.tight_layout()
    plt.savefig('case_studies.png')
    print("已生成核心案例对比图：case_studies.png")


if __name__ == "__main__":
    generate_case_studies()