import csv
import json
from pathlib import Path

import cv2
import numpy as np

SOURCES = ["source_1", "source_2", "source_3"]
EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif"}
BASE = Path("data/curated/phase1/sudoku/train")
OUT = Path("data/derived/phase1/debug_steps/main")
OUT.mkdir(parents=True, exist_ok=True)
CELLS_OUT = Path("data/derived/phase1/cells")


def load(imagepath: str) -> np.ndarray:
    img = cv2.imread(imagepath)
    if img is None:
        raise ValueError(f"Could not read image: {imagepath}")
    return img


def pad(img: np.ndarray, px: int = 20) -> np.ndarray:
    return cv2.copyMakeBorder(img, px, px, px, px, cv2.BORDER_CONSTANT, value=(255, 255, 255))


def preprocess(img: np.ndarray, dsize: int = 11) -> np.ndarray:
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    # clahe = cv2.createCLAHE(clipLimit=4.0, tileGridSize=(7, 7))
    # gray = clahe.apply(gray)
    close = cv2.morphologyEx(
        gray,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dsize, dsize)),
    )
    close = np.where(close == 0, 1, close)
    div = (np.uint16(gray) * 256) / np.uint16(close)
    return np.uint8(cv2.normalize(div, None, 0, 255, cv2.NORM_MINMAX))


def detect(img: np.ndarray) -> tuple[np.ndarray | None, np.ndarray | None, list[np.ndarray] | None, np.ndarray | None]:
    _, thresh = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    thresh = cv2.dilate(
        thresh,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
        iterations=2,
    )
    cnts, _ = cv2.findContours(thresh, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

    grid = None
    area = np.array(img.shape).prod() / 4

    for cnt in cnts:
        temp = cv2.contourArea(cnt)
        if temp > area:
            grid = cnt
            area = temp

    if grid is None:
        return None, None, None, None

    hull = cv2.convexHull(grid)
    mask = np.zeros(img.shape, dtype=np.uint8)
    cv2.drawContours(mask, [hull], 0, 255, -1)
    isolated = img.copy()
    isolated[mask == 0] = 255

    center, _, angle = cv2.minAreaRect(hull)
    if angle < -45.0:
        angle += 90.0

    matrix = cv2.getRotationMatrix2D(center, angle, 1)
    isolated = cv2.warpAffine(isolated, matrix, (isolated.shape[1], isolated.shape[0]), borderValue=255)
    return isolated, thresh, cnts, grid


def straighten(img: np.ndarray, grid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    peri = cv2.arcLength(grid, True)
    hull = cv2.convexHull(grid)
    approx = cv2.approxPolyDP(hull, 0.02 * peri, True)

    if len(approx) != 4:
        rect = cv2.minAreaRect(hull)
        approx = np.array([cv2.boxPoints(rect)], dtype=np.float32)

    pts = approx.reshape(4, 2).astype(np.float32)
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).flatten()
    src = np.array([
        pts[np.argmin(s)],       # top-left
        pts[np.argmin(d)],       # top-right
        pts[np.argmax(s)],       # bottom-right
        pts[np.argmax(d)],       # bottom-left
    ], dtype=np.float32)

    size = int(max(
        np.linalg.norm(src[1] - src[0]),
        np.linalg.norm(src[2] - src[1]),
        np.linalg.norm(src[3] - src[2]),
        np.linalg.norm(src[0] - src[3]),
    ))

    dst = np.array([
        [0, 0],
        [size - 1, 0],
        [size - 1, size - 1],
        [0, size - 1],
    ], dtype=np.float32)

    M = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(img, M, (size, size), borderValue=255), src


def load_all_ground_truth(base: Path) -> dict:
    gt = {}

    csv_path = base / "source_1" / "labels" / "outlines_sorted.csv"
    if csv_path.exists():
        with open(csv_path) as f:
            for row in csv.DictReader(f):
                fname = Path(row["filepath"]).name
                corners = np.array([
                    [int(row["p1_x"]), int(row["p1_y"])],
                    [int(row["p2_x"]), int(row["p2_y"])],
                    [int(row["p3_x"]), int(row["p3_y"])],
                    [int(row["p4_x"]), int(row["p4_y"])],
                ], dtype=np.float32)
                gt[("source_1", fname)] = corners

    csv_path = base / "source_2" / "labels" / "_annotations.csv"
    if csv_path.exists():
        with open(csv_path) as f:
            for row in csv.DictReader(f):
                fname = row["filename"]
                bbox = np.array([
                    int(row["xmin"]), int(row["ymin"]),
                    int(row["xmax"]), int(row["ymax"]),
                ], dtype=np.float32)
                key = ("source_2", fname)
                gt.setdefault(key, []).append(bbox)

    labels_dir = base / "source_3" / "labels"
    if labels_dir.exists():
        for jf in sorted(labels_dir.iterdir()):
            if jf.suffix.lower() != ".json":
                continue
            with open(jf) as f:
                d = json.load(f)
            corners = np.array([
                d["top_left"], d["top_right"],
                d["bottom_right"], d["bottom_left"],
            ], dtype=np.float32)
            gt[("source_3", jf.with_suffix(".jpg").name)] = corners

    return gt


def polygon_iou(poly1: np.ndarray, poly2: np.ndarray) -> float:
    p1 = poly1.astype(np.float32).reshape(4, 2)
    p2 = poly2.astype(np.float32).reshape(4, 2)
    _, inter = cv2.intersectConvexConvex(p1, p2, handleNested=True)
    if inter is None:
        return 0.0
    area_i = cv2.contourArea(inter)
    area_u = cv2.contourArea(p1) + cv2.contourArea(p2) - area_i
    return area_i / area_u if area_u > 0 else 0.0


def bbox_iou(a: np.ndarray, b: np.ndarray) -> float:
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    if x2 <= x1 or y2 <= y1:
        return 0.0
    area_i = (x2 - x1) * (y2 - y1)
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return area_i / (area_a + area_b - area_i)


# def unsharp(img: np.ndarray, alpha: float = 6.0) -> np.ndarray:
#     blurred = cv2.GaussianBlur(img, (3, 3), sigmaX=0)
#     return cv2.addWeighted(img, 1.0 + alpha, blurred, -alpha, 0)


def laplacian_sharpen(img: np.ndarray) -> np.ndarray:
    kernel = np.array([[-1, -1, -1],
                       [-1, 10, -1],
                       [-1, -1, -1]], dtype=np.float32)
    return cv2.filter2D(img, -1, kernel)


PAD_PX = 20
IOU_THRESHOLD = 0.9       # IoU above which = correct (source_2)
gt_lookup = load_all_ground_truth(BASE)

stats = {
    src: {"total": 0, "detected": 0, "no_grid": 0, "failed": 0, "no_gt": 0,
          "correct": 0, "corner_err": [], "max_err": [], "ious": []}
    for src in SOURCES
}

count = 0
for src in SOURCES:
    img_dir = BASE / src / "images"
    if not img_dir.exists():
        continue
    for f in sorted(img_dir.iterdir()):
        if f.suffix.lower() not in EXT:
            continue

        stats[src]["total"] += 1
        key = (src, f.name)
        gt_entry = gt_lookup.get(key)

        img = load(str(f))
        orig_h, orig_w = img.shape[:2]
        img = pad(img)
        proc = preprocess(img)
        isolated, thresh, cnts, grid = detect(proc)

        if isolated is None:
            stats[src]["no_grid"] += 1
            print(f"NO GRID: {src}/{f.name}")
            continue

        stats[src]["detected"] += 1

        h, w = img.shape[:2]
        scale = 300 / max(h, w)
        size = (int(w * scale), int(h * scale))

        overlay = img.copy()
        cv2.drawContours(overlay, cnts, -1, (0, 255, 0), 2)
        cv2.drawContours(overlay, [grid], -1, (0, 0, 255), 3)

        try:
            straightened, corners = straighten(img, grid)
            straightened = cv2.cvtColor(straightened, cv2.COLOR_BGR2GRAY)
            straightened_panel = cv2.resize(cv2.cvtColor(straightened, cv2.COLOR_GRAY2BGR), size)
            corner_overlay = overlay.copy()
            for i, (x, y) in enumerate(corners.astype(int)):
                cv2.circle(corner_overlay, (x, y), 6, (255, 0, 0), -1)
                cv2.putText(corner_overlay, str(i), (x + 8, y - 8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
            if gt_entry is not None and src in ("source_1", "source_3"):
                gt_padded = gt_entry + PAD_PX
                for i, (x, y) in enumerate(gt_padded.astype(int)):
                    cv2.rectangle(corner_overlay, (x - 5, y - 5), (x + 5, y + 5), (0, 255, 255), 2)
                    cv2.putText(corner_overlay, f"gt{i}", (x - 20, y - 12),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
            corner_panel = cv2.resize(corner_overlay, size)

            correct_flag = False
            correct_flag = False
            if gt_entry is not None:
                detected = corners - PAD_PX
                if src in ("source_1", "source_3"):
                    errs = np.linalg.norm(detected - gt_entry, axis=1)
                    mean_err = float(errs.mean())
                    stats[src]["corner_err"].append(mean_err)
                    stats[src]["max_err"].append(float(errs.max()))
                    stats[src]["ious"].append(polygon_iou(detected, gt_entry))
                    thresh_px = max(orig_h, orig_w) / 100
                    if mean_err < thresh_px:
                        stats[src]["correct"] += 1
                        correct_flag = True
                elif src == "source_2":
                    db = np.array([
                        detected[:, 0].min(), detected[:, 1].min(),
                        detected[:, 0].max(), detected[:, 1].max(),
                    ], dtype=np.float32)
                    best = max(bbox_iou(db, b) for b in gt_entry)
                    stats[src]["ious"].append(best)
                    if best >= IOU_THRESHOLD:
                        stats[src]["correct"] += 1
                        correct_flag = True
            else:
                stats[src]["no_gt"] += 1

            if correct_flag:
                cell_dir = CELLS_OUT / src / f.stem
                if not cell_dir.exists():
                    cell_dir.mkdir(parents=True)
                cell_src = cv2.resize(straightened, (1260, 1260))
                cell_src = laplacian_sharpen(cell_src)
                for r in range(9):
                    for c in range(9):
                        cell = cell_src[r * 140:(r + 1) * 140, c * 140:(c + 1) * 140]
                        cv2.imwrite(str(cell_dir / f"row{r}_col{c}.jpg"), cell)

        except Exception:
            stats[src]["failed"] += 1
            straightened_panel = np.zeros((*size[::-1], 3), dtype=np.uint8)
            cv2.putText(straightened_panel, "FAILED", (10, size[1] // 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            corner_panel = np.zeros((*size[::-1], 3), dtype=np.uint8)

        panels = [
            cv2.resize(img, size),
            cv2.resize(cv2.cvtColor(proc, cv2.COLOR_GRAY2BGR), size),
            cv2.resize(cv2.cvtColor(thresh, cv2.COLOR_GRAY2BGR), size),
            cv2.resize(overlay, size),
            corner_panel,
            straightened_panel,
        ]

        title_bar = np.zeros((30, sum(p.shape[1] for p in panels), 3), dtype=np.uint8)
        titles = ["Original", "Preprocessed", "Otsu", "Contours", "Corners", "Straightened"]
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

print(f"\nDone. {count} images -> {OUT}")

print("\n" + "=" * 110)
print("ACCURACY SUMMARY")
print("=" * 110)
header = (
    f"{'Source':<12} {'Total':>6} {'Detect':>7} {'NoGrid':>7} {'Fail':>5} {'NoGT':>5}  "
    f"{'Correct':>7} {'%Corr':>7}  {'MeanCornerErr':>14} {'MaxCornerErr':>13} {'MeanIoU':>8}"
)
print(header)
print("-" * 110)
for src in SOURCES:
    s = stats[src]
    n_ce = len(s["corner_err"])
    correct = s["correct"]
    total_gt = n_ce + (len(s["ious"]) - n_ce if src == "source_2" else 0) + s["no_gt"]
    pct = f"{correct / max(total_gt, 1) * 100:>6.1f}%" if total_gt else "    — "
    mean_ce = f"{np.mean(s['corner_err']):>8.2f}px" if n_ce else "      —  "
    max_ce = f"{np.mean(s['max_err']):>8.2f}px" if n_ce else "      —  "
    mean_iou = f"{np.mean(s['ious']):>7.4f}" if s["ious"] else "    —  "
    print(
        f"{src:<12} {s['total']:>6} {s['detected']:>7} {s['no_grid']:>7} "
        f"{s['failed']:>5} {s['no_gt']:>5}  {correct:>7} {pct:>7}  "
        f"{mean_ce:>14} {max_ce:>13} {mean_iou:>8}"
    )
print("=" * 110)
print(f"  Thresholds: CornerErr < 1/100 of max(h,w) (source_1/3)  |  IoU >= {IOU_THRESHOLD} (source_2)")
print("  CornerErr    = mean Euclidean distance per corner (detected vs ground truth)")
print("  IoU          = intersection-over-union of quadrilaterals (source_1/3) or bounding boxes (source_2)")
print("  %Correct     = percentage of images with GT that pass the threshold")
print("=" * 110)
