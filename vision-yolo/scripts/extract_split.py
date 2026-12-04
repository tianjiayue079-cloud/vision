"""Sample and deduplicate the recorded clips, then export reviewed YOLO labels."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
CLASS = "yellow_toy"

def read_annotations(file):
    result = defaultdict(list)
    with file.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            key = row["video"], int(row["frame"])
            result[key].append(tuple(int(row[col]) for col in ("class_id", "x1", "y1", "x2", "y2")))
    return result

def yolo_lines(boxes, width, height):
    for class_id, x1, y1, x2, y2 in boxes:
        if class_id != 0 or not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
            raise ValueError(f"Invalid annotation {class_id, x1, y1, x2, y2}")
        coords = ((x1+x2)/(2*width), (y1+y2)/(2*height), (x2-x1)/width, (y2-y1)/height)
        yield f"{class_id} " + " ".join(f"{v:.7f}" for v in coords) + "\n"

def extract_clip(clip, recordings, dataset, annotations, interval):
    name, split = clip["source"], clip["split"]
    capture = cv2.VideoCapture(str(recordings / f"{name}.mp4"))
    if not capture.isOpened():
        raise ValueError(f"Cannot decode {name}")
    previous = None
    rows = []
    index = 0
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            current = index
            index += 1
            if current % interval:
                continue
            key = name, current
            if key not in annotations:
                raise ValueError(f"Missing reviewed labels for {key}")
            boxes = annotations[key]
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            duplicate = previous is not None and (cv2.absdiff(gray, previous) > 15).mean() < 0.004
            stem = f"{name}_{current:06d}"
            rows.append((name, split, current, stem+".jpg", len(boxes),
                         "near_duplicate" if duplicate else "kept"))
            if duplicate:
                continue
            previous = gray
            ok, jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 94])
            if not ok:
                raise ValueError(f"Could not write image {stem}")
            (dataset / "images" / split / (stem+".jpg")).write_bytes(jpg.tobytes())
            height, width = frame.shape[:2]
            (dataset / "labels" / split / (stem+".txt")).write_text(
                "".join(yolo_lines(boxes, width, height)), encoding="ascii", newline="\n")
    finally:
        capture.release()
    if index != clip["frames"]:
        raise ValueError(f"Frame count differs from the manifest for {name}")
    return rows

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--recordings", type=Path, default=ROOT / "recordings")
    parser.add_argument("--annotations", type=Path, default=ROOT / "annotations/boxes.csv")
    parser.add_argument("--dataset", type=Path, default=ROOT / "dataset")
    parser.add_argument("--interval", type=int, default=6)
    args = parser.parse_args()
    if args.interval < 1:
        parser.error("--interval must be positive")
    folders = [args.dataset / kind / split for kind in ("images", "labels")
               for split in ("train", "val", "test")]
    if any(folder.is_dir() and any(folder.iterdir()) for folder in folders):
        parser.error("dataset already contains files; choose a new --dataset")
    for folder in folders:
        folder.mkdir(parents=True, exist_ok=True)
    clips = json.loads((args.recordings / "clips.json").read_text(encoding="utf-8"))["clips"]
    if len({c["source"] for c in clips}) != 3 or sorted(c["split"] for c in clips) != ["test","train","val"]:
        raise ValueError("The source manifest must assign three independent videos to distinct splits")
    labels = read_annotations(args.annotations)
    rows = [row for clip in clips for row in
            extract_clip(clip, args.recordings, args.dataset, labels, args.interval)]
    with (args.dataset / "frames.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(("video", "split", "frame", "image", "objects", "status"))
        writer.writerows(rows)
    (args.dataset / "data.yaml").write_text(
        "path: .\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n  0: " + CLASS + "\n",
        encoding="utf-8", newline="\n")
    kept = [row for row in rows if row[-1] == "kept"]
    if len(kept) < 60:
        raise RuntimeError("Fewer than 60 usable images after deduplication")
    for split in ("train", "val", "test"):
        group = [r for r in kept if r[1] == split]
        if not group or not sum(r[4] for r in group):
            raise ValueError(f"No annotated target in {split}")
        print(split, len(group), "images;", sum(r[4] for r in group), "boxes")
    print(len(rows) - len(kept), "near-duplicate frames excluded")

if __name__ == "__main__":
    main()
