from ultralytics import YOLO

model = YOLO("ultralytics/cfg/models/26/yolo26_cbam.yaml").load("yolo26n.pt")  # build from YAML and transfer weights

# Train the model with VOC optimized hyperparameters
results = model.train(
    data="./datasets/data.yaml",
    epochs=100,            
    imgsz=640,     
    batch=64,         
    close_mosaic=10,      
    copy_paste=0.3,        
    mixup=0.1,            
    cos_lr=True,          
    lr0=0.008,           
    warmup_epochs=6.0,    
    patience=10,          
    box=7.5,              
    cls=0.5,                      
)
