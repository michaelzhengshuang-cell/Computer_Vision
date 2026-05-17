"""在验证集上评估 YOLO 检测模型，并打印 mAP 等指标。"""

import argparse

from ultralytics import YOLO


# 使用官方预训练权重、或未写入 data 的权重时，需指定 data（否则无法验证）
model = YOLO("/home/ZhengShuang/WorkStation/NLP/YOLOV26_1/runs/detect/train-3/weights/best.pt")
metrics = model.val(data="./datasets/data.yaml",conf=0.01,iou=0.1)

box = metrics.box
