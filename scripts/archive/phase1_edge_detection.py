import cv2
import os
import sys
from pathlib import Path

CURATED_TRAIN = Path("data/curated/phase1/sudoku/train")
OUTPUT_DIR = Path("data/derived/phase1/debug_steps/cannyWithThresh100-200")
LOW_THRESH = 100
HIGH_THRESH = 200

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif"}


def process_image(img_path: Path, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)

    img = cv2.imread(str(img_path))
    if img is None:
        print(f"  WARN: could not read {img_path}", file=sys.stderr)
        return

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, LOW_THRESH, HIGH_THRESH)

    out_path = out_dir / img_path.name
    cv2.imwrite(str(out_path), edges)
    print(f"  saved -> {out_path}")


def main():
    if not CURATED_TRAIN.exists():
        print(f"ERROR: {CURATED_TRAIN} not found", file=sys.stderr)
        sys.exit(1)

    image_count = 0
    for root, dirs, files in os.walk(CURATED_TRAIN):
        root_path = Path(root)
        for f in sorted(files):
            if Path(f).suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            img_path = root_path / f
            rel_parent = root_path.relative_to(CURATED_TRAIN)
            out_dir = OUTPUT_DIR / rel_parent
            process_image(img_path, out_dir)
            image_count += 1

    print(f"\nDone. Processed {image_count} images.")


if __name__ == "__main__":
    main()
