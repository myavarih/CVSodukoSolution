import cv2
import numpy as np
import os
import sys
from pathlib import Path

CURATED_TRAIN = Path("data/curated/phase1/sudoku/train")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif"}
SOURCES = ["source_1", "source_2", "source_3"]

CLAHE_CLIP = 2.0
CLAHE_TILE = (8, 8)

OUTPUT_SOBEL = Path("data/derived/phase1/debug_steps/clahe_sobel_ksize3")
OUTPUT_CANNY = Path("data/derived/phase1/debug_steps/clahe_cannyWithThresh70-150")

LOW_THRESH = 70
HIGH_THRESH = 150


def process_image(img_path: Path, out_sobel: Path, out_canny: Path):
    out_sobel.mkdir(parents=True, exist_ok=True)
    out_canny.mkdir(parents=True, exist_ok=True)

    img = cv2.imread(str(img_path))
    if img is None:
        print(f"  WARN: could not read {img_path}", file=sys.stderr)
        return

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    clahe = cv2.createCLAHE(clipLimit=CLAHE_CLIP, tileGridSize=CLAHE_TILE)
    enhanced = clahe.apply(gray)

    # Sobel
    grad_x = cv2.Sobel(enhanced, cv2.CV_64F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(enhanced, cv2.CV_64F, 0, 1, ksize=3)
    mag = cv2.magnitude(grad_x, grad_y)
    mag = np.clip(mag, 0, 255).astype(np.uint8)
    cv2.imwrite(str(out_sobel / img_path.name), mag)

    # Canny
    edges = cv2.Canny(enhanced, LOW_THRESH, HIGH_THRESH)
    cv2.imwrite(str(out_canny / img_path.name), edges)

    print(f"  sobel -> {out_sobel / img_path.name}")
    print(f"  canny -> {out_canny / img_path.name}")


def main():
    if not CURATED_TRAIN.exists():
        print(f"ERROR: {CURATED_TRAIN} not found", file=sys.stderr)
        sys.exit(1)

    count = 0
    for src in SOURCES:
        src_dir = CURATED_TRAIN / src / "images"
        if not src_dir.exists():
            print(f"WARN: {src_dir} not found, skipping", file=sys.stderr)
            continue

        for f in sorted(os.listdir(src_dir)):
            if Path(f).suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            img_path = src_dir / f
            out_sobel = OUTPUT_SOBEL / src / "images"
            out_canny = OUTPUT_CANNY / src / "images"
            process_image(img_path, out_sobel, out_canny)
            count += 1

    print(f"\nDone. Processed {count} images (source_1 + source_2, CLAHE).")


if __name__ == "__main__":
    main()
