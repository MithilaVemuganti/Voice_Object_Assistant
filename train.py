from ultralytics import YOLO

# Load base model
model = YOLO("yolov8n.pt")

# Train
model.train(
    data="data.yaml",
    epochs=50,
    imgsz=640,
    task="detect"
)
