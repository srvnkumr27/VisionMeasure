from ultralytics import YOLO

print("Downloading YOLO11 Nano COCO model...")

model = YOLO("yolo11n.pt")

print("Model download successfull!")
print("Number of COCO classes:",len(model.names))

for class_id, class_name in model.names.items():
    print(class_id, class_name)