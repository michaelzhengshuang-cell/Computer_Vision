import torch.nn as nn
from torchvision import models
from config import Config


def get_model():
    # 加载预训练的 MobileNetV2
    model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V1)

    # 冻结卷积基逻辑（对应你报错的地方）
    if Config.FREEZE_BACKBONE:
        for param in model.features.parameters():
            param.requires_grad = False
        print("已冻结卷积基，仅训练分类头。")

    # 修改分类头：MobileNetV2 的 classifier 是一个 Sequential
    # [0] 是 Dropout, [1] 是 Linear
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, Config.NUM_CLASSES)

    return model.to(Config.DEVICE)