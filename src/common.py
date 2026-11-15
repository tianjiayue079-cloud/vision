from pathlib import Path
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results'
OUT.mkdir(parents=True, exist_ok=True)

def save(name, image):
    if not cv2.imwrite(str(OUT / name), image):
        raise RuntimeError(f'保存失败: {name}')

def panel(items, columns, size=(400, 300)):
    tiles = []
    for title, img in items:
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        w, h = size
        scale = min(w / img.shape[1], h / img.shape[0])
        scaled = cv2.resize(img, (max(1, round(img.shape[1]*scale)), max(1, round(img.shape[0]*scale))))
        tile = np.full((h+38, w, 3), 245, np.uint8)
        y, x = 38+(h-scaled.shape[0])//2, (w-scaled.shape[1])//2
        tile[y:y+scaled.shape[0], x:x+scaled.shape[1]] = scaled
        cv2.putText(tile, title, (12, 26), cv2.FONT_HERSHEY_SIMPLEX, .65, (30,30,30), 1, cv2.LINE_AA)
        tiles.append(tile)
    while len(tiles) % columns:
        tiles.append(np.full_like(tiles[0], 245))
    return np.vstack([np.hstack(tiles[i:i+columns]) for i in range(0,len(tiles),columns)])
