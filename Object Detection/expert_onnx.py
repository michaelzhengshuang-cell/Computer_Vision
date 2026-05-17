from ultralytics import YOLO

# Load the model
model = YOLO("yolo26x.pt")

# Export the model to ONNX format
model.export(format="onnx")