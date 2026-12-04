"""Verify dataset integrity and render each annotation for visual inspection."""
import argparse
import csv
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import yaml

from common import ROOT

def read_jpg(path):
    return cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)

def make_preview(path, label):
    image = read_jpg(path)
    if image is None:
        raise ValueError(f"Unreadable image: {path}")
    h, w = image.shape[:2]
    for line in label.splitlines():
        cls, x, y, bw, bh = map(float, line.split())
        if not (cls == 0 and bw > 0 and bh > 0 and
                -1e-6 <= x-bw/2 <= x+bw/2 <= 1+1e-6 and
                -1e-6 <= y-bh/2 <= y+bh/2 <= 1+1e-6):
            raise ValueError(f"Invalid annotation: {path} {line}")
        a = (round((x-bw/2)*w), round((y-bh/2)*h))
        b = (round((x+bw/2)*w)-1, round((y+bh/2)*h)-1)
        cv2.rectangle(image, a, b, (129, 249, 123), 2)
    return image

def contact_sheet(samples, columns, tile_w, tile_h):
    rows = (len(samples) + columns - 1) // columns
    target = np.full((rows*(tile_h+23), columns*tile_w, 3), 246, np.uint8)
    for index, (caption, image) in enumerate(samples):
        y = index // columns * (tile_h + 23)
        x = index % columns * tile_w
        target[y:y+tile_h, x:x+tile_w] = cv2.resize(image, (tile_w, tile_h))
        cv2.putText(target, caption, (x+5, y+tile_h+15), cv2.FONT_HERSHEY_SIMPLEX,
                    0.43, (27, 34, 44), 1, cv2.LINE_AA)
    return target

def jpg(path, image):
    cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 93])[1].tofile(path)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, default=ROOT / "dataset")
    parser.add_argument("--qa", type=Path, default=ROOT / ".local" / "annotation_qa")
    args = parser.parse_args()
    dataset = args.dataset
    manifest = list(csv.DictReader((dataset / "frames.csv").open(encoding="utf-8")))
    kept = [r for r in manifest if r["status"] == "kept"]
    if len(kept) < 60:
        raise ValueError("Fewer than 60 usable images")
    args.qa.mkdir(parents=True, exist_ok=True)
    config = yaml.safe_load((dataset / "data.yaml").read_text(encoding="utf-8"))
    assert config["names"] == {0: "yellow_toy"}
    examples = []
    sources_by_split = {}
    for split in ("train", "val", "test"):
        images = {p.stem: p for p in (dataset / config[split]).glob("*.jpg")}
        labels = {p.stem: p for p in (dataset / "labels" / split).glob("*.txt")}
        rows = [r for r in kept if r["split"] == split]
        assert images.keys() == labels.keys() == {Path(r["image"]).stem for r in rows}, split
        sources = {r["video"] for r in rows}
        sources_by_split[split] = sources
        counts = Counter(r["video"] for r in rows)
        print(split, dict(counts), "positives:", sum(int(r["objects"]) for r in rows))
        assert any(int(r["objects"]) for r in rows), f"No positives in {split}"
        for source in sorted(sources):
            samples = []
            for row in [r for r in rows if r["video"] == source]:
                stem = Path(row["image"]).stem
                label = labels[stem].read_text(encoding="ascii")
                assert len(label.splitlines()) == int(row["objects"]), stem
                samples.append((stem, make_preview(images[stem], label)))
            jpg(args.qa / f"{source}.jpg", contact_sheet(samples, 7, 160, 284))
            positive = [item for item in samples if
                        labels[item[0]].read_text(encoding="ascii").strip()]
            examples.append((f"{split}  {positive[4][0]}", positive[4][1]))
    assert sum(len(s) for s in sources_by_split.values()) == len(set.union(*sources_by_split.values()))
    example_dir = ROOT / "docs"
    example_dir.mkdir(exist_ok=True)
    jpg(example_dir / "annotations.jpg", contact_sheet(examples, 3, 255, 453))

if __name__ == "__main__":
    main()

