from ultralytics import YOLO

# Load a COCO-pretrained YOLO26n model
model = YOLO("ultralytics/cfg/models/26/yolo26_cbam.yaml").load("yolo26n.pt")  # build from YAML and transfer weights

# Train the model on the COCO8 example dataset for 100 epochs
results = model.train(data="./datasets/data.yaml", epochs=100, imgsz=640,batch=64,optimizer="AdamW",lr0=0.001)