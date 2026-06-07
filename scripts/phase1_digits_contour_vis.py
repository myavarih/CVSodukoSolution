import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sodukoGenerator.digits import load, preprocess, detect, straighten

SOURCES = ["source_1", "source_2", "source_3"]
EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif"}
BASE = Path("data/curated/phase1/sudoku/train")
OUT = Path("data/derived/phase1/debug_steps/digits_contour_vis")
OUT.mkdir(parents=True, exist_ok=True)

count = 0
for src in SOURCES:
    img_dir = BASE / src / "images"
    if not img_dir.exists():
        continue
    for f in sorted(img_dir.iterdir()):
        if f.suffix.lower() not in EXT:
            continue

        img = load(str(f))
        proc = preprocess(img)
        isolated, thresh, cnts, grid = detect(proc)

        if isolated is None:
            print(f"NO GRID: {src}/{f.name}")
            continue

        h, w = img.shape[:2]
        scale = 300 / max(h, w)
        size = (int(w * scale), int(h * scale))

        overlay = img.copy()
        cv2.drawContours(overlay, cnts, -1, (0, 255, 0), 2)
        cv2.drawContours(overlay, [grid], -1, (0, 0, 255), 3)

        try:
            straightened = straighten(isolated)
            straightened_panel = cv2.resize(cv2.cvtColor(straightened, cv2.COLOR_GRAY2BGR), size)
        except Exception:
            straightened_panel = np.zeros((*size[::-1], 3), dtype=np.uint8)
            cv2.putText(straightened_panel, "FAILED", (10, size[1] // 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

        panels = [
            cv2.resize(img, size),
            cv2.resize(cv2.cvtColor(proc, cv2.COLOR_GRAY2BGR), size),
            cv2.resize(cv2.cvtColor(thresh, cv2.COLOR_GRAY2BGR), size),
            cv2.resize(overlay, size),
            straightened_panel,
        ]

        title_bar = np.zeros((30, sum(p.shape[1] for p in panels), 3), dtype=np.uint8)
        titles = ["Original", "Preprocessed", "Otsu", "Contours", "Straightened"]
        cx = 0
        for title, panel in zip(titles, panels):
            tw, _ = cv2.getTextSize(title, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)[0]
            x = cx + (panel.shape[1] - tw) // 2
            cv2.putText(title_bar, title, (x, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            cx += panel.shape[1]

        out_img = np.vstack([title_bar, np.hstack(panels)])
        out_path = OUT / f"{src}_{f.stem}_contours.jpg"
        cv2.imwrite(str(out_path), out_img)
        count += 1

print(f"Done. {count} images -> {OUT}")
