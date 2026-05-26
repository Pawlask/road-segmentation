from ultralytics import YOLO

model = YOLO("/home/s190752/projektGrupowy3/runs/segment/results/train-6/weights/best.pt")

if __name__ == '__main__':
    metrics = model.val(
        data="/home/s190752/projektGrupowy3/dataset_yolo_converted/bdd100k_lane_seg.yaml",
        imgsz=640,
        batch=16,
        device=1,
        split='val',
        #plots=True,
        boxes=False,
    )

    print(f"\n--- WYNIKI TESTU ---")
    print(f"Średnia precyzja (mAP50-95): {metrics.seg.map:.4f}")
    print(f"Średnia precyzja (mAP50): {metrics.seg.map50:.4f}")