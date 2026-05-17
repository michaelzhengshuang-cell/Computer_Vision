# Computer Vision

基于 **PASCAL VOC 2012** 的计算机视觉课程实践仓库。本仓库按不同视觉任务划分为独立子项目，涵盖**多标签图像分类**与**目标检测**两大方向，均围绕 VOC 2012 的 20 类目标展开实验、对比与调优。

---

## 项目结构

```
Computer_Vision/
├── Multi-label Image Classification/   # 多标签分类
│   └── README.md                       # 环境、实验记录与运行说明
├── Object Detection/                   # 目标检测（YOLO26n）
│   └── README.md                       # 环境、数据集、训练与评估说明
└── README.md                           # 本文件（总体介绍）
```

---

## 子项目概览

| 子项目 | 任务类型 | 核心模型 | 主要成果 |
|--------|----------|----------|----------|
| [Multi-label Image Classification](./Multi-label%20Image%20Classification/) | 多标签分类 | MobileNetV2（ImageNet 预训练） | **mAP ≈ 84.8%**（基线要求 ≥ 80%） |
| [Object Detection](./Object%20Detection/) | 目标检测 | YOLO26n | **mAP@0.5 ≈ 72.9%**，**mAP@0.5:0.95 ≈ 54.7%**（MixUp + Copy-paste 增强） |

两个子项目均采用**控制变量 / 消融实验**的方式，对比优化器、损失函数、数据增强等策略对性能的影响，并记录训练动态与类别级分析。

---

## 数据集

- **PASCAL VOC 2012**：20 个物体类别（person、car、cat、dog、aeroplane 等）
- 分类任务：多标签标注（一张图可含多个类别）
- 检测任务：边界框标注（XML → YOLO 格式转换）

各子项目对数据划分、目录布局及预处理有独立说明，请以对应 README 为准。

---

## 快速开始

1. 克隆本仓库：
   ```bash
   git clone https://github.com/michaelzhengshuang-cell/Computer_Vision.git
   cd Computer_Vision
   ```
2. 根据你要运行的任务，进入对应子目录并阅读该目录下的 **README**：
   - 多标签分类 → [Multi-label Image Classification/README.md](./Multi-label%20Image%20Classification/README.md)
   - 目标检测 → [Object Detection/README.md](./Object%20Detection/README.md)

每个子项目的 README 中包含：**环境依赖**、**数据集准备**、**训练 / 验证 / 推理命令**、**实验对比表**及**常见问题**等完整说明。本仓库根目录不提供重复的操作步骤，避免文档不同步。

---

## 技术栈（概览）

| 方向 | 主要框架 / 库 |
|------|----------------|
| 多标签分类 | PyTorch、AMP、MobileNetV2 |
| 目标检测 | PyTorch、Ultralytics YOLO26、OpenCV |

具体版本与安装命令见各子项目 README。

---

## 说明

- 本仓库为课程实践与实验记录用途，代码与文档以可复现实验为主。
- 检测子目录内包含基于 Ultralytics 的 YOLO 工程及大量示例 / 文档，**课程相关脚本与说明以子目录根级 README 及所列 `.py` 训练脚本为准**。

---

## 作者

[michaelzhengshuang-cell](https://github.com/michaelzhengshuang-cell)
