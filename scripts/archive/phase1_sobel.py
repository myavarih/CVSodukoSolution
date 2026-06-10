import cv2
import numpy as np
import os
import sys
from pathlib import Path

CURATED_TRAIN = Path("data/curated/phase1/sudoku/train")
REFERENCE_IMAGE = CURATED_TRAIN / "source_3/images/sudoku_0001.jpg"
OUTPUT_DIR = Path("data/derived/phase1/debug_steps/sobel_ksize3_histMatched")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif"}


def compute_histogram_cdf(gray_img):
    hist = cv2.calcHist([gray_img], [0], None, [256], [0, 256]).flatten()
    cdf = hist.cumsum()
    cdf = cdf / cdf[-1]
    return cdf


def match_histogram(source_gray, ref_cdf):
    src_hist = cv2.calcHist([source_gray], [0], None, [256], [0, 256]).flatten()
    src_cdf = src_hist.cumsum()
    src_cdf = src_cdf / src_cdf[-1]

    mapping = np.zeros(256, dtype=np.uint8)
    for i in range(256):
        diff = np.abs(ref_cdf - src_cdf[i])
        mapping[i] = np.argmin(diff)

    return cv2.LUT(source_gray, mapping)


def sobel_edges(gray_img):
    grad_x = cv2.Sobel(gray_img, cv2.CV_64F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(gray_img, cv2.CV_64F, 0, 1, ksize=3)
    magnitude = cv2.magnitude(grad_x, grad_y)
    magnitude = np.clip(magnitude, 0, 255).astype(np.uint8)
    return magnitude


def process_image(img_path: Path, out_dir: Path, ref_cdf):
    out_dir.mkdir(parents=True, exist_ok=True)

    img = cv2.imread(str(img_path))
    if img is None:
        print(f"  WARN: could not read {img_path}", file=sys.stderr)
        return

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    matched = match_histogram(gray, ref_cdf)
    edges = sobel_edges(matched)

    out_path = out_dir / img_path.name
    cv2.imwrite(str(out_path), edges)
    print(f"  saved -> {out_path}")


def main():
    if not CURATED_TRAIN.exists():
        print(f"ERROR: {CURATED_TRAIN} not found", file=sys.stderr)
        sys.exit(1)

    ref_img = cv2.imread(str(REFERENCE_IMAGE))
    if ref_img is None:
        print(f"ERROR: could not read reference {REFERENCE_IMAGE}", file=sys.stderr)
        sys.exit(1)
    ref_gray = cv2.cvtColor(ref_img, cv2.COLOR_BGR2GRAY)
    ref_cdf = compute_histogram_cdf(ref_gray)
    print(f"Reference: {REFERENCE_IMAGE}")

    sources = ["source_1", "source_2", "source_3"]
    image_count = 0

    for src in sources:
        src_dir = CURATED_TRAIN / src / "images"
        if not src_dir.exists():
            print(f"WARN: {src_dir} not found, skipping", file=sys.stderr)
            continue

        for f in sorted(os.listdir(src_dir)):
            if Path(f).suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            img_path = src_dir / f
            out_dir = OUTPUT_DIR / src / "images"
            process_image(img_path, out_dir, ref_cdf)
            image_count += 1

    print(f"\nDone. Processed {image_count} images.")


if __name__ == "__main__":
    main()
