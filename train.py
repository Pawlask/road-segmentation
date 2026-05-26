from ultralytics import YOLO
import torch

print(torch.cuda.is_available())

model = YOLO("yolo11n-seg.pt")

if __name__ == '__main__':
    results = model.train(
        data="/home/s190752/projektGrupowy3/dataset_yolo_converted",
        epochs=35,
        imgsz=640,
        patience=10,
        batch=-1,
        workers=0,
        device=3,
        optimizer="AdamW",
        project="results",
        name="train"
    )