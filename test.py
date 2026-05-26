from ultralytics import YOLO

model = YOLO("/home/s190752/projektGrupowy3/runs/segment/results/train-6/weights/best.pt")

if __name__ == '__main__':
    results = model.predict(
        source="/home/s190752/projektGrupowy3/dataset_yolo_converted/images/val",
        imgsz=640,
        device=1,
        save=True,
        boxes=False,
        project="results",
        name="test"
    )