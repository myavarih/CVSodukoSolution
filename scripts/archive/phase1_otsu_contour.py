import cv2
import numpy as np
from pathlib import Path

CURATED = Path("data/curated/phase1/sudoku/train")
OUT_VIZ = Path("data/derived/phase1/debug_steps/otsu_contour_viz")
OUT_OTSU = Path("data/derived/phase1/debug_steps/otsu_binary")
SOURCES = ["source_1", "source_2", "source_3"]
EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif"}
CLAHE_CLIP = 2.0
CLAHE_TILE = (8, 8)

count = 0
for src in SOURCES:
    curated_src = CURATED / src / "images"
    if not curated_src.exists():
        continue
    for f in sorted(curated_src.iterdir()):
        if f.suffix.lower() not in EXT:
            continue
        img = cv2.imread(str(f))
        if img is None:
            continue
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        clahe = cv2.createCLAHE(clipLimit=CLAHE_CLIP, tileGridSize=CLAHE_TILE)
        enhanced = clahe.apply(gray)

        _, binary = cv2.threshold(enhanced, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        vis = img.copy()
        cv2.drawContours(vis, contours, -1, (0, 255, 0), 2)

        h, w = img.shape[:2]
        scale = 400 / max(h, w)
        size = (int(w * scale), int(h * scale))

        panels = np.hstack(
            [
                cv2.resize(cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR), size),
                cv2.resize(vis, size),
            ]
        )

        viz_dir = OUT_VIZ / src / "images"
        viz_dir.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(viz_dir / f.name), panels)

        otsu_dir = OUT_OTSU / src / "images"
        otsu_dir.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(otsu_dir / f.name), binary)
        count += 1

print(f"Done. {count} images -> {OUT_VIZ} (viz) + {OUT_OTSU} (binary)")
