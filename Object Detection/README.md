# PASCAL VOC 2012 目标检测（YOLO26n）

基于 **PASCAL VOC 2012** 的 YOLO26n 目标检测实验工程。在 **MixUp + Copy-paste** 等数据增强策略下，验证集 **mAP@0.5 ≈ 72.9%**、**mAP@0.5:0.95 ≈ 54.7%**

---

## 环境配置

| 配置项 | 说明 |
|--------|------|
| 操作系统 | Ubuntu 22.04.4 LTS |
| GPU | NVIDIA RTX A6000（48GB） |
| CUDA | 13.2 |
| Python | 3.12.x |
| PyTorch | 2.11.0（与 CUDA 版本匹配） |

### 依赖安装

```bash
# 进入项目根目录
cd Object Detection

# 建议使用 Conda 创建独立环境
conda create -n yolo26 python=3.12 -y
conda activate yolo26

# 安装 PyTorch（按官网选择与 CUDA 匹配的命令）
# https://pytorch.org/get-started/locally/

# 以可编辑模式安装本仓库（Ultralytics YOLO26 分支）
pip install -e .
```

主要依赖：`torch`、`torchvision`、`opencv-python`、`ultralytics` 及其在 `pyproject.toml` 中声明的包。

### 预训练权重

将 **YOLO26n** 预训练权重放到项目根目录或 `models/` 下，例如：

- `yolo26n.pt`
- `models/yolo26n.pt`

使用 `YOLO("models/yolo26n.pt")`加载模型

---

## 数据集路径与目录结构

### 数据说明

- **数据集**：PASCAL VOC 2012，**20 类**（person、car、cat、dog、aeroplane、bicycle 等）。
- **划分**（本实验）：训练集 **5717** 张、验证集 **5832** 张；保留截断与困难样本。
- **标注**：原始为 XML，需转为 YOLO 归一化格式（`class_id x_center y_center width height`，数值均在 `[0, 1]`）。

### 推荐目录布局

```
YOLOV26_1/
├── datasets/
│   ├── data.yaml              # 数据集配置（需自行准备，见下方示例）
│   ├── train_data/
│   │   ├── images/            # 训练图像
│   │   └── labels/            # 与图像同名的 .txt 标签
│   └── val_data/              # 验证集（名称可自定义，与 data.yaml 一致即可）
│       ├── images/
│       └── labels/
├── yolo26n.pt                   # 或 models/yolo26n.pt
└── runs/detect/                 # 训练输出（权重、曲线、args.yaml）
```

### `datasets/data.yaml` 示例

路径相对于 `data.yaml` 所在目录，或写绝对路径：

```yaml
path: .  # 可选：数据集根目录

train: train_data/images
val: val_data/images   # 若验证集目录名不同，请相应修改

nc: 20
names:
  0: aeroplane
  1: bicycle
  2: bird
  3: boat
  4: bottle
  5: bus
  6: car
  7: cat
  8: chair
  9: cow
  10: diningtable
  11: dog
  12: horse
  13: motorbike
  14: person
  15: pottedplant
  16: sheep
  17: sofa
  18: train
  19: tvmonitor
```

也可使用 Ultralytics 内置 **`VOC.yaml`** 自动下载并转换（需联网）：

```bash
yolo detect train data=ultralytics/cfg/datasets/VOC.yaml model=yolo26n.pt epochs=100 imgsz=640
```

本实验脚本统一使用 **`./datasets/data.yaml`**，与课程自定义划分保持一致。

### VOC XML → YOLO 转换要点

1. 由 `(xmin, ymin, xmax, ymax)` 计算中心点与宽高，再除以图像宽高得到归一化坐标。
2. 每行标签：`类别ID x y w h`。
3. 图像与标签文件名一一对应（仅扩展名不同）。

---

## 运行步骤

### 1. 基线训练

```bash
python base_line.py
```

默认：`imgsz=640`，`batch=64`，`epochs=100`，优化器与增强为框架默认（`optimizer=auto`）。

### 2. 推荐方案：MixUp + Copy-paste（最佳检测性能）

```bash
# 完整增强（MixUp + Copy-paste）
python "Augmentation .py"

# 仅 MixUp（实验表明与组合策略效果接近）
python "Augmentation _Mix.py"

# 高分辨率 + AdamW 变体
python Imge_Size_960.py
```

`Augmentation .py` 中与论文一致的核心超参示例：

- `mixup=0.1`，`copy_paste=0.3`
- `close_mosaic=10`（最后 10 轮关闭 Mosaic）
- `imgsz=960`，`batch=64`，`epochs=100`，`patience=10`
- `lr0=0.008`，`cos_lr=True`，`warmup_epochs=6`

### 3. 对比实验脚本

| 脚本 | 用途 |
|------|------|
| `SGD.py` / `AdamW.py` | 不同优化器对比 |
| `base_line_smooth.py` | 标签平滑 |
| `base_line_CBAM.py` / `CBAM_AdamW.py` | 引入 CBAM 注意力（本数据集上性能下降，仅供消融） |
| `Augmentation _CBAM.py` | 增强 + CBAM |
| `Augmentation _Copy.py` | 侧重 Copy-paste |
| `Augmentation _LabelSmooth.py` | 增强 + 标签平滑 |
| `Low_Augmentation .py` | 低增强（小目标/标注噪声场景） |
| `Cls_focal_LabelSmooth.py` | 分类分支 Focal + Label Smoothing |

### 4. 验证集评估

修改 `val_model.py` 中权重路径后执行：

```bash
python val_model.py
```

示例：`model.val(data="./datasets/data.yaml", conf=0.01, iou=0.1)`。

### 5. 推理与可视化

修改 `detect.py` 中的 `best.pt` 路径与图像目录：

```bash
python detect.py
```

默认对 `datasets/train_data/images` 预测，结果保存在 `runs/detect/predict*`。

### 6. 导出 ONNX

```bash
python expert_onnx.py
```

### 7. CLI 方式（可选）

```bash
yolo detect train data=./datasets/data.yaml model=yolo26n.pt epochs=100 imgsz=640 batch=64
yolo detect val model=runs/detect/train/weights/best.pt data=./datasets/data.yaml
yolo detect predict model=runs/detect/train/weights/best.pt source=datasets/train_data/images
```

训练日志、权重与 `args.yaml` 位于 **`runs/detect/<实验名>/`**。

---

## 算力适配与调整

实验在 **RTX A6000（48GB）** 上完成主训练；分类任务在 **RTX 4060 Ti（8GB）** 上运行。检测任务峰值显存应控制在显卡容量的 **80% 以内**，避免 OOM。

### 论文实测（YOLO26n，batch=64）

| 配置 | 输入尺寸 | 峰值显存 | 占 48GB 比例 | 单轮耗时（约） |
|------|----------|----------|--------------|----------------|
| optimizer=auto | 640×640 | 12.34 GB | 25.7% | — |
| + CBAM | 640×640 | 17.12 GB | 35.7% | — |
| 数据增强（MixUp+Copy-paste 等） | 640×640 | 22.79 GB | 47.5% | ~45 s |
| 高分辨率训练 | 960×960 | 更高 | 需实测 | — |

### 显存不足时的调整建议

按优先级依次尝试：

1. **减小 `batch`**：如 `64 → 32 → 16`（对显存影响最大）。
2. **减小 `imgsz`**：如 `960 → 800 → 640`（`Imge_Size_960.py` 显存占用明显高于 640）。
3. **关闭或减弱增强**：将 `mixup`、`copy_paste` 设为 `0`，或降低 `mosaic`（参考 `Low_Augmentation .py`）。
4. **使用更小模型**：保持 `yolo26n.pt`，勿误用 `yolo26x.pt` 等大模型。
5. **训练参数**：`workers=4`（Windows 可适当减小）；`cache=False`；必要时 `amp=True`（默认开启）。
6. **8GB 显卡参考起点**：

```python
model.train(
    data="./datasets/data.yaml",
    epochs=100,
    imgsz=640,
    batch=8,          # 或 4，按 nvidia-smi 峰值调整
    mixup=0.1,
    copy_paste=0.1,   # 可适当降低
    close_mosaic=10,
)
```

7. **多卡**：`device=0,1` 或 `device=[0,1]`，并配合更大总 batch。

### 优化器选择（消融结论）

| 优化器 | mAP@0.5 | mAP@0.5:0.95 | 说明 |
|--------|---------|--------------|------|
| auto（默认） | 0.709 | 0.530 | 基线 |
| AdamW（lr0=0.01） | 0.687 | 0.473 | 略低于 auto |
| SGD | 0.693 | 0.510 | 略低于 auto |
| **数据增强（MixUp 等）** | **0.729** | **0.547** | **推荐** |

**MixUp** 为性能提升关键；**CBAM** 在本数据集上会带来负向影响，仅作对比实验。

---

## 实验结果摘要

| 指标 | 数值 |
|------|------|
| mAP@0.5 | 72.90% |
| mAP@0.5:0.95 | 54.70% |
| 训练轮数 | 100 |
| 模型 | YOLO26n（约 2.4M 参数） |

---

## 项目结构（检测相关）

```
├── base_line.py              # 基线训练
├── Augmentation .py          # MixUp + Copy-paste（推荐）
├── Augmentation _Mix.py      # 仅 MixUp
├── base_line_CBAM.py         # CBAM 消融
├── CBAM_AdamW.py
├── val_model.py              # 验证
├── detect.py                 # 推理
├── expert_onnx.py            # ONNX 导出
├── ultralytics/cfg/models/26/
│   ├── yolo26.yaml
│   └── yolo26_cbam.yaml      # CBAM 结构（nc=20）
└── runs/detect/              # 训练产物
```

---

## 常见问题

**Q：`FileNotFoundError: datasets/data.yaml`**  
A：按上文创建 `datasets/` 目录与 `data.yaml`，并放置图像与标签。

**Q：CUDA out of memory**  
A：降低 `batch` 与 `imgsz`，参考「算力适配与调整」一节。

**Q：验证时提示缺少 data**  
A：`val()` 必须传入 `data="./datasets/data.yaml"`（见 `val_model.py`）。

**Q：Windows 下多进程报错**  
A：在 `train()` 中设置 `workers=0` 或 `4`，脚本入口使用 `if __name__ == "__main__":`。
