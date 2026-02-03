from ultralytics import YOLO
from PIL import Image

model = YOLO(r"D:\Project\chamdiemchosinhvien\runs_train3\weights\best.pt")

results = model(
    r"D:\Project\chamdiemchosinhvien\dataset\images\train\bc72993a-z7497593371508_dd4e886a724348d1699e0dfee90daa03.jpg",
    conf=0.2,    
    imgsz=1280,   
    iou=0.5       
)


for r in results:
    print(f"Số box tìm thấy: {len(r.boxes)}")

    im_array = r.plot() 
    im = Image.fromarray(im_array[..., ::-1])
    im.show()
    im.save("result_fixed.png")