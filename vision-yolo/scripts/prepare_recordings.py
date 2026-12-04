"""Make silent video copies for the experiment and assign each clip to one split."""
import argparse
import json
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SIZE = (360, 640)
FPS = 30

def transcode(source, destination):
    capture = cv2.VideoCapture(str(source))
    if not capture.isOpened():
        raise ValueError(f"Cannot open {source.name}")
    source_fps = capture.get(cv2.CAP_PROP_FPS)
    writer = imageio_ffmpeg.write_frames(
        str(destination), SIZE, fps=FPS, pix_fmt_in="bgr24", codec="libx264",
        quality=9, macro_block_size=1, output_params=["-map_metadata", "-1", "-movflags", "+faststart"],
    )
    count = 0
    writer.send(None)
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            resized = cv2.resize(frame, SIZE, interpolation=cv2.INTER_AREA)
            writer.send(np.ascontiguousarray(resized))
            count += 1
    finally:
        capture.release()
        writer.close()
    if count == 0:
        raise ValueError(f"No frames decoded: {source.name}")
    return {"frames": count, "original_fps": round(source_fps, 3),
            "seconds": round(count/FPS, 3)}

def main():
    parser = argparse.ArgumentParser()
    for split in ("train", "val", "test"):
        parser.add_argument(f"--{split}", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "recordings")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    sources = [args.train.resolve(), args.val.resolve(), args.test.resolve()]
    if len(set(sources)) != len(sources):
        parser.error("Please supply three different recordings")
    clips = []
    for index, split in enumerate(("train", "val", "test"), 1):
        source = f"video{index:02}"
        details = transcode(sources[index-1], args.output / f"{source}.mp4")
        clips.append({"source": source, "split": split, **details})
        print(source, split, details)
    config = {"width": SIZE[0], "height": SIZE[1], "fps": FPS, "clips": clips}
    (args.output / "clips.json").write_text(
        json.dumps(config, indent=2) + "\n", encoding="utf-8", newline="\n")

if __name__ == "__main__":
    main()
