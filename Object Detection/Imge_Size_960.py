from ultralytics import YOLO

model = YOLO("models/yolo26n.pt")

# Train the model with VOC optimized hyperparameters
results = model.train(
    data="./datasets/data.yaml",
    epochs=100,            
    imgsz=960,     
    batch=64,         
    close_mosaic=10,      
    copy_paste=0.3,        
    mixup=0.1,            
    cos_lr=True,          
    lr0=0.001,         
    warmup_epochs=6.0,    
    patience=10,          
    box=7.5,              
    cls=0.5,     
    optimizer="AdamW",                                     
)