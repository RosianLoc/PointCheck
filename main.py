from ultralytics import YOLO
from multiprocessing import freeze_support

def main():
    # Load model
    model = YOLO("yolov8n.pt") 
    
    # Train
    results = model.train(
        data="mydata.yaml",     
        epochs=150,   
        imgsz=1024,                   
        batch=16,       
        device=0,
        project=r"D:\Project\chamdiemchosinhvien", 
        name="runs_train"         
    )

if __name__ == "__main__":
    freeze_support()
    main()