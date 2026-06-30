import cv2
import numpy as np
from pathlib import Path

CURATED = Path("data/curated/phase1/sudoku/train")
EDGE_DIR = Path("data/derived/phase1/debug_steps/cannyWithThresh100-170_histMatchedToSource3Single")
OUT = Path("data/derived/phase1/debug_steps/contour_from_edges")
SOURCES = ["source_1", "source_2", "source_3"]
EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif"}

count = 0
for src in SOURCES:
    edge_src = EDGE_DIR / src / "images"
    curated_src = CURATED / src / "images"
    if not edge_src.exists():
        continue
    for ep in sorted(edge_src.iterdir()):
        if ep.suffix.lower() not in EXT:
            continue
        edges = cv2.imread(str(ep), cv2.IMREAD_GRAYSCALE)
        if edges is None:
            continue
        _, binary = cv2.threshold(edges, 127, 255, cv2.THRESH_BINARY)
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        orig = cv2.imread(str(curated_src / ep.name))
        if orig is None:
            continue
        vis = orig.copy()
        cv2.drawContours(vis, contours, -1, (0, 255, 0), 2)

        h, w = orig.shape[:2]
        scale = 400 / max(h, w)
        size = (int(w * scale), int(h * scale))

        panels = np.hstack(
            [
                cv2.resize(cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR), size),
                cv2.resize(vis, size),
            ]
        )

        out_dir = OUT / src / "images"
        out_dir.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_dir / ep.name), panels)
        count += 1

print(f"Done. {count} images -> {OUT}")
