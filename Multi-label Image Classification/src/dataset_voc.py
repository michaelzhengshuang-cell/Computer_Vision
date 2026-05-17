import torch
from torchvision import datasets, transforms
from PIL import Image
import os

# 注意：因为在同一个文件夹下，直接导入 config
from config import Config


class VOCMultiLabelDataset(datasets.VOCDetection):
    """
    自定义数据集类：将 VOC 的检测标注转换为多标签分类格式
    """

    def __init__(self, *args, **kwargs):
        super(VOCMultiLabelDataset, self).__init__(*args, **kwargs)
        # 建立类别到索引的映射：{'aeroplane': 0, 'bicycle': 1, ...}
        self.cat2idx = {cat: i for i, cat in enumerate(Config.CLASSES)}

    def __getitem__(self, index):
        # 1. 调用父类方法获取原始图片和 XML 字典
        img, target = super(VOCMultiLabelDataset, self).__getitem__(index)

        # 2. 提取 XML 中的所有物体类别 (数据处理核心步骤)
        objs = target['annotation']['object']
        if not isinstance(objs, list):
            objs = [objs]

        # 3. 构建 20 维的 Multi-hot 向量（1.0 表示存在该物体）
        labels = torch.zeros(Config.NUM_CLASSES)
        for obj in objs:
            cls_name = obj['name']
            if cls_name in self.cat2idx:
                labels[self.cat2idx[cls_name]] = 1.0

        return img, labels


def get_dataloader(image_set='train'):
    """
    创建并返回数据加载器
    :param image_set: 'train' 获取训练集，'val' 获取验证集
    """
    # --- 数据处理：定义图像增强和预处理策略 ---
    if image_set == 'train':
        transform = transforms.Compose([
            transforms.RandomResizedCrop(224),  # 随机裁剪到 224x224
            transforms.RandomHorizontalFlip(),  # 随机水平翻转
            transforms.ColorJitter(brightness=0.2, contrast=0.2),  # 亮度对比度增强
            transforms.ToTensor(),  # 转为 Tensor 并归一化到 [0, 1]
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])  # 标准归一化

        ])
    else:
        # 验证集不需要增强，只需要调整大小和中心裁剪
        transform = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])

    # --- 实例化数据集 ---
    dataset = VOCMultiLabelDataset(
        root=Config.DATA_ROOT,
        year='2012',
        image_set=image_set,
        download=False,  # 假设你已手动放置在 data 文件夹下
        transform=transform
    )

    # --- 创建 DataLoader ---
    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=Config.BATCH_SIZE,
        shuffle=(image_set == 'train'),  # 训练集打乱，验证集不打乱
        num_workers=4,  # 多线程读取
        pin_memory=True  # 4060Ti 加速
    )

    return loader


# (可选) 测试代码：直接运行此文件可检查数据是否能读取
if __name__ == "__main__":
    # 模拟简单的配置
    print("正在测试数据读取...")
    try:
        test_loader = get_dataloader('train')
        imgs, labels = next(iter(test_loader))
        print(f"成功读取一个批次！图片形状: {imgs.shape}, 标签形状: {labels.shape}")
    except Exception as e:
        print(f"读取失败，请检查路径。错误信息: {e}")