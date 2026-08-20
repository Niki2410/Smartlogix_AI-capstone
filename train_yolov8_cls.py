

from ultralytics import YOLO

def main():
    model = YOLO("yolov8n-cls.pt")

    results = model.train(
        data=r"data\drone_damage",
        epochs=50,
        imgsz=224,
        batch=8,
        patience=15,
        project="runs/classify",
        name="drone_damage_v1",
        device="cpu",          # <-- here
    )

    print("Training complete.")
    print(f"Best model saved at: {results.save_dir}")

if __name__ == "__main__":
    main()