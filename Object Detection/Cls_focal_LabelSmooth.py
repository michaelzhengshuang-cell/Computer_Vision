"""检测训练：分类 BCE + label smoothing + focal；框回归增益与默认一致。

说明：
- 框回归分支在 BboxLoss 中已固定使用 CIoU（见 ultralytics/utils/loss.py 中 bbox_iou(..., CIoU=True)），
  没有单独的 ``box: CIoU`` 字符串配置；``box=7.5`` 表示 IoU 项的损失增益（与 default.yaml 一致）。
- ``label_smoothing`` / ``focal_loss`` 仅作用于检测头分类 BCE（任务对齐后的软标签）。
"""

from ultralytics import YOLO

if __name__ == "__main__":
    model = YOLO("yolo26n.pt")

    model.train(
        data="./datasets/data.yaml",
        epochs=100,
        imgsz=640,
        batch=64,
        name="detect_cls_focal_smooth",
        # 分类：不平衡 + 抗噪（漏标时软化软目标，focal 压低易分类负样本权重）
        label_smoothing=0.1,
        focal_loss=True,
        focal_gamma=1.5,
        focal_alpha=0.25,
        # 回归 / DFL 增益（CIoU 已在库内启用，此处为权重）
        box=7.5,
        cls=0.5,
        dfl=1.5,
    )
