import cv2
from ultralytics import YOLO

model = YOLO("yolo11n.pt")

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

if not cap.isOpened():
    print("Webcam not found!")
    exit()

target_classes = [
    "bottle",
    "book",
    "cup",
    "cell phone",
    "laptop",
    "chair"
]

class_ids = [
    class_id
    for class_id, name in model.names.items()
    if name in target_classes
]

while True:

    success, frame = cap.read()

    if not success:
        break

    result = model.predict(
        source=frame,
        imgsz=320,
        conf=0.4,
        classes=class_ids,
        device="cpu",
        max_det=10,verbose=False
    )

    output = result[0].plot()

    cv2.imshow("VisionMeasure AI - COCO Detection",output)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
