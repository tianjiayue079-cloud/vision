"""Shared paths and runtime setup for the coursework experiment."""
import os
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
LOCAL = ROOT / ".local"
DATASET = ROOT / "dataset" / "data.yaml"
WEIGHTS = RUNS / "train" / "weights" / "best.pt"

def configure_runtime():
    runtime_directory = LOCAL / "ultralytics"
    runtime_directory.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("YOLO_CONFIG_DIR", str(runtime_directory))
    os.environ.setdefault("YOLO_AUTOINSTALL", "false")
    os.environ.setdefault("YOLO_VERBOSE", "True")
    os.environ.setdefault("MPLCONFIGDIR", str(LOCAL / "matplotlib"))
    import torch
    from ultralytics import settings

    settings.update({"sync": False})
    torch.set_num_threads(min(8, os.cpu_count() or 1))

def local_dataset_yaml(source):
    """Resolve the published YAML's dataset-relative path for Ultralytics."""
    source = source.resolve()
    config = yaml.safe_load(source.read_text(encoding="utf-8"))
    config["path"] = (source.parent / config["path"]).resolve().as_posix()
    LOCAL.mkdir(exist_ok=True)
    destination = LOCAL / "dataset.yaml"
    destination.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    return destination
