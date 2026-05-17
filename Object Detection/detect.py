from ultralytics import YOLO
import os


model = YOLO("runs/detect/train-4/weights/best.pt",task="detect")  


IMAGE_FOLDER = "datasets/train_data/images"


results = model.predict(
    source=IMAGE_FOLDER,
    save=True,
    save_txt=True,
    save_conf=True,
    conf=0.5,
)