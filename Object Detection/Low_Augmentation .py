"""低增强训练：适配小目标 + 标注噪声（不做补标时减轻强增广副作用）。

检测任务实际生效的是 v8_transforms 中的 mosaic / copy_paste / mixup / cutmix、
RandomPerspective(translate, scale, …)、HSV、翻转等。
erasing、auto_augment 仅用于 Ultralytics 分类管线；写入 train 参数可覆盖默认值并在
runs/.../args.yaml 中记录，对 detect 训练图像增广无直接影响。
"""

from ultralytics import YOLO

if __name__ == "__main__":
    model = YOLO("yolo26n.pt")

    model.train(
        data="./datasets/data.yaml",
        epochs=100,
        imgsz=640,
        batch=64,
        name="lr0_0.004",
        lr0=0.004,
        cos_lr=True ,
        iou=0.6,
        
        # --- 低增强：小目标 + 标签噪声 ---
        mosaic=0.2,
        copy_paste=0.0,
        mixup=0.0,
        cutmix=0.0,
        erasing=0.1,
        auto_augment=None,
        close_mosaic=15,
        fliplr=0.5,
        hsv_h=0.01,
        hsv_s=0.5,
        hsv_v=0.3,
        translate=0.05,
        scale=0.4,
        
    )
