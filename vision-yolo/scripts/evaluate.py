"""Evaluate best.pt on the independent test split and save the measured metrics."""
import argparse
import json
from pathlib import Path

from common import DATASET, RUNS, WEIGHTS, configure_runtime, local_dataset_yaml

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=DATASET)
    parser.add_argument("--weights", type=Path, default=WEIGHTS)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--imgsz", type=int, default=416)
    parser.add_argument("--name", default="test")
    args = parser.parse_args()
    configure_runtime()
    from ultralytics import YOLO

    metrics = YOLO(str(args.weights)).val(
        data=str(local_dataset_yaml(args.data)), split="test", device=args.device,
        imgsz=args.imgsz, batch=8, workers=0, conf=0.001, plots=True,
        project=str(RUNS), name=args.name,
    )
    data = {
        "split": "test", "weights": args.weights.name, "imgsz": args.imgsz,
        "precision": float(metrics.box.mp), "recall": float(metrics.box.mr),
        "mAP50": float(metrics.box.map50), "mAP50-95": float(metrics.box.map),
    }
    file = Path(metrics.save_dir) / "metrics.json"
    file.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(data, indent=2))

if __name__ == "__main__":
    main()

