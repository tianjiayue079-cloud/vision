"""Run best.pt on a held-out clip and write a browser-playable annotated MP4."""
import argparse
import csv
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np

from common import DATASET, ROOT, RUNS, WEIGHTS, configure_runtime

def label_box(path, width, height):
    text = path.read_text(encoding="ascii").strip()
    if not text:
        return None
    _, x, y, w, h = map(float, text.split())
    return np.array([(x-w/2)*width, (y-h/2)*height, (x+w/2)*width, (y+h/2)*height])

def iou(a, b):
    overlap = np.maximum(0, np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2])).prod()
    area_a = (a[2:] - a[:2]).prod()
    area_b = (b[2:] - b[:2]).prod()
    return float(overlap / (area_a + area_b - overlap)) if overlap else 0.0

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=Path, default=WEIGHTS)
    held_out = ROOT / "recordings/video03.mp4"
    parser.add_argument("--source", type=Path, default=held_out)
    parser.add_argument("--output", type=Path, default=RUNS / "predict")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--conf", type=float, default=0.067)
    parser.add_argument("--imgsz", type=int, default=416)
    args = parser.parse_args()
    capture = cv2.VideoCapture(str(args.source))
    try:
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = capture.get(cv2.CAP_PROP_FPS)
    finally:
        capture.release()
    if min(width, height, fps) <= 0:
        raise RuntimeError(f"Could not read source video metadata: {args.source}")
    args.output.mkdir(parents=True, exist_ok=True)
    labels = DATASET.parent / "labels" / "test"
    use_test_labels = args.source.resolve() == held_out
    configure_runtime()
    from ultralytics import YOLO

    result_stream = YOLO(str(args.weights)).predict(
        source=str(args.source), stream=True, imgsz=args.imgsz, conf=args.conf,
        device=args.device, verbose=False,
    )
    target = args.output / f"{args.source.stem}_pred.mp4"
    writer = imageio_ffmpeg.write_frames(
        str(target), (width, height), fps=fps, pix_fmt_in="bgr24", quality=8,
        codec="libx264", macro_block_size=1, output_params=["-movflags", "+faststart"],
    )
    writer.send(None)
    sample_frames = {}
    frame_count = 0
    try:
        with (args.output / "frame_results.csv").open("w", newline="", encoding="utf-8") as handle:
            fields = ["frame", "second", "predictions", "top_conf", "x1", "y1", "x2", "y2",
                      "labeled_objects", "best_iou"]
            csv_writer = csv.DictWriter(handle, fieldnames=fields)
            csv_writer.writeheader()
            for index, result in enumerate(result_stream):
                frame_count += 1
                annotated = result.plot(conf=True, labels=True, line_width=2)
                writer.send(np.ascontiguousarray(annotated))
                boxes = result.boxes.xyxy.cpu().numpy()
                confs = result.boxes.conf.cpu().numpy()
                row = {"frame": index, "second": f"{index/fps:.3f}", "predictions": len(boxes)}
                if len(boxes):
                    top = int(np.argmax(confs))
                    row.update(dict(zip(("x1", "y1", "x2", "y2"), (f"{v:.1f}" for v in boxes[top]))))
                    row["top_conf"] = f"{confs[top]:.4f}"
                label = labels / f"{args.source.stem}_{index:06}.txt"
                if use_test_labels and label.is_file():
                    truth = label_box(label, width, height)
                    row["labeled_objects"] = int(truth is not None)
                    if truth is not None:
                        row["best_iou"] = f"{max((iou(b, truth) for b in boxes), default=0):.4f}"
                csv_writer.writerow(row)
                if len(boxes) and index in (24, 48, 96, 132, 264):
                    sample_frames[index] = annotated.copy()
    finally:
        writer.close()
    if not frame_count:
        raise RuntimeError("No video frames were sent through the detector")
    if sample_frames:
        screenshot = next(iter(sample_frames.values()))
        cv2.imencode(".jpg", screenshot, [cv2.IMWRITE_JPEG_QUALITY, 94])[1].tofile(
            args.output / "inference.jpg")
    print(f"{frame_count} frames -> {target.name}")

if __name__ == "__main__":
    main()

