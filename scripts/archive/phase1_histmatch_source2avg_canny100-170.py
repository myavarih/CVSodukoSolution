import cv2
import numpy as np
import os
import sys
from pathlib import Path

CURATED_TRAIN = Path("data/curated/phase1/sudoku/train")
OUTPUT_DIR = Path("data/derived/phase1/debug_steps/cannyWithThresh100-170_histMatchedToSource2Avg")
LOW_THRESH = 100
HIGH_THRESH = 170
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif"}


def compute_cdf(hist):
    cdf = hist.cumsum()
    cdf = cdf / cdf[-1]
    return cdf


def average_histogram_from_source(source_dir: Path):
    hist_sum = np.zeros(256, dtype=np.float64)
    count = 0
    for f in sorted(os.listdir(source_dir)):
        if Path(f).suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        img = cv2.imread(str(source_dir / f))
        if img is None:
            continue
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        hist = cv2.calcHist([gray], [0], None, [256], [0, 256]).flatten()
        hist_sum += hist
        count += 1
    avg_hist = hist_sum / count
    print(f"  Averaged {count} histograms from {source_dir}")
    return avg_hist


def match_histogram(source_gray, ref_cdf):
    src_hist = cv2.calcHist([source_gray], [0], None, [256], [0, 256]).flatten()
    src_cdf = src_hist.cumsum()
    src_cdf = src_cdf / src_cdf[-1]

    mapping = np.zeros(256, dtype=np.uint8)
    for i in range(256):
        diff = np.abs(ref_cdf - src_cdf[i])
        mapping[i] = np.argmin(diff)

    return cv2.LUT(source_gray, mapping)


def process_image(img_path: Path, out_dir: Path, ref_cdf):
    out_dir.mkdir(parents=True, exist_ok=True)

    img = cv2.imread(str(img_path))
    if img is None:
        print(f"  WARN: could not read {img_path}", file=sys.stderr)
        return

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    matched = match_histogram(gray, ref_cdf)
    edges = cv2.Canny(matched, LOW_THRESH, HIGH_THRESH)

    out_path = out_dir / img_path.name
    cv2.imwrite(str(out_path), edges)
    print(f"  saved -> {out_path}")


def main():
    if not CURATED_TRAIN.exists():
        print(f"ERROR: {CURATED_TRAIN} not found", file=sys.stderr)
        sys.exit(1)

    source2_dir = CURATED_TRAIN / "source_2" / "images"
    if not source2_dir.exists():
        print(f"ERROR: source_2 not found at {source2_dir}", file=sys.stderr)
        sys.exit(1)

    print("Computing average histogram from source_2...")
    avg_hist = average_histogram_from_source(source2_dir)
    ref_cdf = compute_cdf(avg_hist)
    print(f"Reference: average histogram of source_2 ({len(os.listdir(source2_dir))} images)")
    print(f"Thresholds: low={LOW_THRESH}, high={HIGH_THRESH}")
    print()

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
