import torch


class Config:
    # 路径配置：因为你在 src 下运行，所以用 ../ 回到根目录找 data
    DATA_ROOT = '../data'
    CHECKPOINT_DIR = '../checkpoints'

    # PASCAL VOC 20 个类别
    CLASSES = [
        'aeroplane', 'bicycle', 'bird', 'boat', 'bottle', 'bus', 'car', 'cat',
        'chair', 'cow', 'diningtable', 'dog', 'horse', 'motorbike', 'person',
        'pottedplant', 'sheep', 'sofa', 'train', 'tvmonitor'
    ]
    NUM_CLASSES = len(CLASSES)

    # 训练超参数
    BATCH_SIZE = 32  # 4060Ti 8G 设 32 很安全
    LR = 8e-5 #1e-4
    EPOCHS = 25
    DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

    # 算力适配与加速
    USE_AMP = True  # 混合精度加速
    FREEZE_BACKBONE = False  # 是否冻结卷积基（设为 False 表示全量微调，效果更好）

    # WEIGHT_DECAY = 1e-2  # L2正则化，防止过拟合
    # SMOOTHING = 0.1  # 标签平滑强度 (Graduate Level 优化)