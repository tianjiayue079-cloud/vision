"""Fine-tune a YOLO11 detector on whole-video-separated training data."""
import argparse
from pathlib import Path

from common import DATASET, RUNS, configure_runtime, local_dataset_yaml

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=DATASET)
    parser.add_argument("--model", default="yolo11n.pt")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--epochs", type=int, default=26)
    parser.add_argument("--imgsz", type=int, default=416)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--name", default="train")
    args = parser.parse_args()
    configure_runtime()
    from ultralytics import YOLO

    model = YOLO(args.model)
    model.train(
        data=str(local_dataset_yaml(args.data)), device=args.device, epochs=args.epochs,
        imgsz=args.imgsz, batch=args.batch, project=str(RUNS), name=args.name,
        workers=0, seed=42, deterministic=True, optimizer="AdamW",
        lr0=0.002, mosaic=0.2, close_mosaic=4, plots=True, amp=False,
    )

if __name__ == "__main__":
    main()

