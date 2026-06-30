import cv2
import numpy as np
from pathlib import Path

SAMPLES = [
    ("source_1", "image1000.jpg"),
    ("source_2", "1Scanned_20241002-0634_jpg.rf.2268449aeb2119abdfa3dd84acf0b69d.jpg"),
    ("source_3", "sudoku_0001.jpg"),
]
BASE = Path("data/curated/phase1/sudoku/train")
OUT = Path("data/derived/phase1/debug_steps/contour_vis")
OUT.mkdir(parents=True, exist_ok=True)

CLAHE_CLIP = 2.0
CLAHE_TILE = (8, 8)
LOW, HIGH = 100, 170

for src, fname in SAMPLES:
    path = BASE / src / "images" / fname
    img = cv2.imread(str(path))
    if img is None:
        print(f"SKIP {path}")
        continue
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    clahe = cv2.createCLAHE(clipLimit=CLAHE_CLIP, tileGridSize=CLAHE_TILE)
    enhanced = clahe.apply(gray)
    edges = cv2.Canny(enhanced, LOW, HIGH)

    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    vis = img.copy()
    cv2.drawContours(vis, contours, -1, (0, 255, 0), 2)

    h, w = img.shape[:2]
    scale = 400 / max(h, w)
    new_w, new_h = int(w * scale), int(h * scale)
    size = (new_w, new_h)

    panels = [
        cv2.resize(img, size),
        cv2.resize(cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR), size),
        cv2.resize(vis, size),
    ]
    out = np.hstack(panels)
    out_path = OUT / f"{src}_{fname.replace('.jpg', '').replace('.jpeg', '')}_contours.jpg"
    cv2.imwrite(str(out_path), out)
    print(f"{src}: {len(contours)} contours -> {out_path}")

print("\nDone.")
