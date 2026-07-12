import csv
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps


# ── Paths ─────────────────────────────────────────────────────────────────────

BASE = Path("./clean/data")
CELLS_OUT = Path("./phase1/cropped_cells")
DEBUG_OUT = Path("./phase1/debug")

CELLS_OUT.mkdir(parents=True, exist_ok=True)
DEBUG_OUT.mkdir(parents=True, exist_ok=True)


# ── Constants ─────────────────────────────────────────────────────────────────

SOURCES = ["source_1", "source_2", "source_3"]
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif"}

GRID_SIZE = 252  # 28 * 9 — each cell comes out exactly 28×28px
CELL_SIZE = GRID_SIZE // 9  # 28px per cell
IOU_THRESHOLD = 0.96  # minimum IoU to count as correct detection (source_2)
THRESH_MODE = "simple_invert"  # "adaptive" or "simple_invert"

# Visualization
PANEL_SIZE = 300  # each debug panel is scaled to this width/height
FONT = cv2.FONT_HERSHEY_SIMPLEX
DOT_RADIUS = 10  # detected corner dot size
DOT_RADIUS_GT = 8  # ground truth corner marker size
LINE_WIDTH = 3  # corner outline thickness

# Corner colors  (BGR)
CLR_DETECTED = (255, 80, 80)  # blue  — detected corners
CLR_GT = (0, 220, 220)  # yellow — ground truth corners
CLR_ERROR = (0, 0, 255)  # red   — error line between detected and GT


# ── Image loading & preprocessing ─────────────────────────────────────────────


def load(path: str) -> np.ndarray:
    img = cv2.imread(path)
    if img is None:
        raise ValueError(f"Could not read image: {path}")
    return img


def preprocess(img: np.ndarray, morph_size: int = 11) -> np.ndarray:
    """
    Normalize uneven illumination so thresholding works reliably across
    different lighting conditions.

    Strategy: divide each pixel by a local background brightness estimate.
    Morphological closing with a large kernel fills in dark grid lines,
    giving us a smooth background-only image to divide against.
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (morph_size, morph_size))
    background = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel)
    background = np.where(background == 0, 1, background)  # avoid division by zero

    normalized = (np.uint16(gray) * 256) / np.uint16(background)
    result = cv2.normalize(normalized, None, 0, 255, cv2.NORM_MINMAX)  # type: ignore
    return np.uint8(result)  # type: ignore


# ── Grid detection ─────────────────────────────────────────────────────────────


def detect_grid(preprocessed: np.ndarray) -> np.ndarray | None:
    """
    Find the sudoku grid contour in a preprocessed grayscale image.

    Approach: Otsu threshold → dilate to close small gaps → find contours →
    return the largest contour that covers more than 25% of the image,
    which should always be the grid.

    Returns None if no grid-sized contour is found.
    """
    _, thresh = cv2.threshold(
        preprocessed,
        0,
        255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU,
    )
    thresh = cv2.dilate(
        thresh,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
        iterations=2,
    )

    contours, _ = cv2.findContours(thresh, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

    # Start threshold at 25% of image area — anything smaller isn't the grid
    min_area = preprocessed.size / 4
    grid = None

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area > min_area:
            grid = cnt
            min_area = area  # keep updating so we always end up with the largest

    return grid


# ── Grid straightening ─────────────────────────────────────────────────────────


def order_corners(pts: np.ndarray) -> np.ndarray:
    """
    Given 4 points in arbitrary order, return them as [TL, TR, BR, BL].

    Uses the property that:
      top-left     has the smallest x+y sum
      bottom-right has the largest  x+y sum
      top-right    has the smallest x-y difference
      bottom-left  has the largest  x-y difference
    """
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).flatten()
    return np.array(
        [
            pts[np.argmin(s)],  # top-left
            pts[np.argmin(d)],  # top-right
            pts[np.argmax(s)],  # bottom-right
            pts[np.argmax(d)],  # bottom-left
        ],
        dtype=np.float32,
    )


def straighten(img: np.ndarray, grid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Warp the detected grid into a flat GRID_SIZE × GRID_SIZE square,
    correcting any perspective distortion or camera angle.

    Steps:
      1. Convex hull   — smooth out jagged contour edges
      2. approxPolyDP  — reduce hull to 4 corner points
      3. order_corners — sort into TL, TR, BR, BL order
      4. getPerspectiveTransform + warpPerspective — flatten to perfect square

    Falls back to minAreaRect if approxPolyDP doesn't yield exactly 4 corners.

    Returns the warped image and the detected source corners (pre-warp).
    """
    hull = cv2.convexHull(grid)
    peri = cv2.arcLength(grid, True)
    approx = cv2.approxPolyDP(hull, 0.02 * peri, True)

    # Fallback: if we didn't get exactly 4 corners, use the minimum bounding rectangle
    if len(approx) != 4:
        rect = cv2.minAreaRect(hull)
        approx = np.array([cv2.boxPoints(rect)], dtype=np.float32)

    src = order_corners(approx.reshape(4, 2).astype(np.float32))

    dst = np.array(
        [
            [0, 0],
            [GRID_SIZE - 1, 0],
            [GRID_SIZE - 1, GRID_SIZE - 1],
            [0, GRID_SIZE - 1],
        ],
        dtype=np.float32,
    )

    M = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(img, M, (GRID_SIZE, GRID_SIZE), borderValue=255)
    return warped, src


def binarize_warped(
    warped: np.ndarray,
    mode: str = "adaptive",
) -> tuple[np.ndarray, np.ndarray]:
    """
    Convert the straightened board to binary form and clean it up.

    Returns:
      - raw threshold output
      - cleaned binary image after morphology

    Uses adaptive thresholding or a simple grayscale inversion on the warped
    image, then removes small noise and suppresses horizontal/vertical line
    segments longer than 23 pixels so cell crops are less contaminated by
    grid artifacts.
    """
    gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY) if warped.ndim == 3 else warped.copy()

    if mode == "adaptive":
        thresh = cv2.adaptiveThreshold(
            gray,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV,
            21,
            8,
        )
    elif mode == "simple_invert":
        thresh = cv2.bitwise_not(gray)

        kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], dtype=np.float32)

        thresh = cv2.filter2D(thresh, ddepth=-1, kernel=kernel)

        return thresh, thresh
    else:
        raise ValueError(f"Unknown threshold mode: {mode}")

    # Remove isolated specks first.
    open_3_circle_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    cleaned = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, open_3_circle_kernel, iterations=1)

    # Extract larger connected horizontal/diagonal structures and remove them.
    open_1x16_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (16, 1))
    open_16x1_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 16))

    feature_1x16 = cv2.morphologyEx(cleaned, cv2.MORPH_OPEN, open_1x16_kernel)
    feature_16x1 = cv2.morphologyEx(cleaned, cv2.MORPH_OPEN, open_16x1_kernel)

    cleaned = cv2.subtract(cleaned, feature_1x16)
    cleaned = cv2.subtract(cleaned, feature_16x1)

    # Reconnect slightly broken strokes after removing the large structures.
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_OPEN, open_3_circle_kernel, iterations=1)
    return thresh, cleaned


# ── Cell extraction ────────────────────────────────────────────────────────────


def save_cells(grid_img: np.ndarray, out_dir: Path) -> None:
    """
    Slice a GRID_SIZE × GRID_SIZE grid image into 81 individual cell images
    and save them as row{r}_col{c}.jpg.
    """
    out_dir.mkdir(parents=True, exist_ok=True)

    for r in range(9):
        for c in range(9):
            cell = grid_img[
                r * CELL_SIZE : (r + 1) * CELL_SIZE,
                c * CELL_SIZE : (c + 1) * CELL_SIZE,
            ]
            cv2.imwrite(str(out_dir / f"row{r}_col{c}.jpg"), cell)


# ── Visualization ──────────────────────────────────────────────────────────────

CORNER_LABELS = ["TL", "TR", "BR", "BL"]


def _scale_to_panel(img: np.ndarray) -> np.ndarray:
    """Resize an image so its longest side equals PANEL_SIZE."""
    h, w = img.shape[:2]
    scale = PANEL_SIZE / max(h, w)
    return cv2.resize(img, (int(w * scale), int(h * scale)))


def _to_bgr(img: np.ndarray) -> np.ndarray:
    """Ensure image is 3-channel BGR."""
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if img.ndim == 2 else img.copy()


def _draw_corner(canvas, pt, label, color, dot_r=DOT_RADIUS):
    """Draw a filled dot and label for a single corner point."""
    x, y = int(pt[0]), int(pt[1])
    cv2.circle(canvas, (x, y), dot_r, color, -1)
    cv2.circle(canvas, (x, y), dot_r, (255, 255, 255), 1)  # white outline for contrast
    cv2.putText(canvas, label, (x + dot_r + 3, y - dot_r), FONT, 0.55, color, 2, cv2.LINE_AA)


def draw_corners_panel(
    img: np.ndarray,
    corners: np.ndarray,
    gt: np.ndarray | None,
    scale: float,
) -> np.ndarray:
    """
    Build the corners debug panel showing:
      - Detected corners as large filled dots with TL/TR/BR/BL labels
      - Ground truth corners as hollow squares (if available)
      - A red error line connecting each detected corner to its GT counterpart
      - Per-corner pixel error printed next to the GT marker

    `scale` converts from original image coordinates to panel coordinates.
    """
    panel = _to_bgr(_scale_to_panel(img))

    # Draw error lines and GT markers first so detected dots render on top
    if gt is not None:
        for i, (det, gt_pt) in enumerate(zip(corners, gt)):
            dx, dy = int(det[0] * scale), int(det[1] * scale)
            gx, gy = int(gt_pt[0] * scale), int(gt_pt[1] * scale)
            err_px = np.linalg.norm(det - gt_pt)

            # Red line from detected → GT
            cv2.line(panel, (dx, dy), (gx, gy), CLR_ERROR, 2, cv2.LINE_AA)

            # GT marker: hollow square
            half = DOT_RADIUS_GT
            cv2.rectangle(panel, (gx - half, gy - half), (gx + half, gy + half), CLR_GT, LINE_WIDTH)

            # Error value next to GT marker
            cv2.putText(
                panel,
                f"{err_px:.1f}px",
                (gx + half + 3, gy + 5),
                FONT,
                0.45,
                CLR_GT,
                1,
                cv2.LINE_AA,
            )

    # Detected corners on top
    for i, pt in enumerate(corners):
        _draw_corner(panel, (pt[0] * scale, pt[1] * scale), CORNER_LABELS[i], CLR_DETECTED)

    return panel


def save_debug_image(
    src: str,
    stem: str,
    img: np.ndarray,
    proc: np.ndarray,
    grid: np.ndarray,
    corners: np.ndarray,
    gt_entry,
    warped_thresh: np.ndarray,
    warped_clean: np.ndarray,
) -> None:
    """
    Save a 6-panel debug strip for one image:
      Original | Preprocessed | Contours | Corners (+ GT diff) |
      Threshold | Morph Cleaned
    """
    h, w = img.shape[:2]
    scale = PANEL_SIZE / max(h, w)

    # ── panels ────────────────────────────────────────────────────────────────
    contour_overlay = _to_bgr(img).copy()
    cv2.drawContours(contour_overlay, [grid], -1, (0, 255, 0), 2)

    panel_orig = _scale_to_panel(_to_bgr(img))
    panel_proc = _scale_to_panel(_to_bgr(proc))
    panel_contours = _scale_to_panel(contour_overlay)
    panel_corner = draw_corners_panel(img, corners, gt_entry, scale)
    panel_thresh = _to_bgr(warped_thresh)
    panel_clean = _to_bgr(warped_clean)

    panels = [panel_orig, panel_proc, panel_contours, panel_corner, panel_thresh, panel_clean]
    titles = [
        "Original",
        "Preprocessed",
        "Contours",
        "Corners",
        "Adaptive Threshold",
        "Morph Cleaned",
    ]

    # Pad all panels to the same height before stacking horizontally
    max_h = max(p.shape[0] for p in panels)
    padded = []
    for p in panels:
        diff = max_h - p.shape[0]
        padded.append(np.pad(p, ((0, diff), (0, 0), (0, 0)), constant_values=30))

    # ── title bar ─────────────────────────────────────────────────────────────
    total_w = sum(p.shape[1] for p in padded)
    title_h = 28
    title_bar = np.full((title_h, total_w, 3), 30, dtype=np.uint8)

    cx = 0
    for title, panel in zip(titles, padded):
        (tw, _), _ = cv2.getTextSize(title, FONT, 0.5, 1)
        x = cx + (panel.shape[1] - tw) // 2
        cv2.putText(title_bar, title, (x, 20), FONT, 0.5, (220, 220, 220), 1, cv2.LINE_AA)
        cx += panel.shape[1]

    # ── legend ────────────────────────────────────────────────────────────────
    legend_h = 22
    legend = np.full((legend_h, total_w, 3), 20, dtype=np.uint8)
    cv2.circle(legend, (12, 11), 6, CLR_DETECTED, -1)
    cv2.putText(legend, "Detected", (22, 15), FONT, 0.4, CLR_DETECTED, 1, cv2.LINE_AA)
    cv2.rectangle(legend, (100, 5), (114, 17), CLR_GT, 2)
    cv2.putText(legend, "Ground truth", (118, 15), FONT, 0.4, CLR_GT, 1, cv2.LINE_AA)
    cv2.line(legend, (218, 11), (232, 11), CLR_ERROR, 2)
    cv2.putText(legend, "Error", (236, 15), FONT, 0.4, CLR_ERROR, 1, cv2.LINE_AA)

    strip = np.vstack([title_bar, np.hstack(padded), legend])
    cv2.imwrite(str(DEBUG_OUT / f"{src}_{stem}_debug.jpg"), strip)


# ── Ground truth loading ───────────────────────────────────────────────────────


def load_ground_truth(base: Path) -> dict:
    """
    Load corner/bounding-box annotations for all three sources into a single
    dict keyed by (source_name, filename).

    source_1 → CSV with explicit corner coordinates (p1_x/y … p4_x/y)
    source_2 → CSV with bounding boxes (xmin, ymin, xmax, ymax)
    source_3 → one JSON file per image with top_left / bottom_right etc.
    """
    gt = {}

    # source_1: corner coordinates CSV
    csv_path = base / "source_1" / "labels" / "outlines_sorted.csv"
    if csv_path.exists():
        with open(csv_path) as f:
            for row in csv.DictReader(f):
                fname = Path(row["filepath"]).name
                gt[("source_1", fname)] = np.array(
                    [
                        [int(row["p1_x"]), int(row["p1_y"])],
                        [int(row["p2_x"]), int(row["p2_y"])],
                        [int(row["p3_x"]), int(row["p3_y"])],
                        [int(row["p4_x"]), int(row["p4_y"])],
                    ],
                    dtype=np.float32,
                )

    # source_2: bounding box CSV (multiple boxes per image possible)
    csv_path = base / "source_2" / "labels" / "annotations.csv"
    if csv_path.exists():
        with open(csv_path) as f:
            for row in csv.DictReader(f):
                bbox = np.array(
                    [
                        int(row["xmin"]),
                        int(row["ymin"]),
                        int(row["xmax"]),
                        int(row["ymax"]),
                    ],
                    dtype=np.float32,
                )
                gt.setdefault(("source_2", row["filename"]), []).append(bbox)

    # source_3: per-image JSON files with named corner keys
    labels_dir = base / "source_3" / "labels"
    if labels_dir.exists():
        for jf in sorted(labels_dir.iterdir()):
            if jf.suffix.lower() != ".json":
                continue
            with open(jf) as f:
                d = json.load(f)
            gt[("source_3", jf.with_suffix(".jpg").name)] = np.array(
                [
                    d["top_left"],
                    d["top_right"],
                    d["bottom_right"],
                    d["bottom_left"],
                ],
                dtype=np.float32,
            )

    return gt


# ── Evaluation metrics ─────────────────────────────────────────────────────────


def polygon_iou(poly1: np.ndarray, poly2: np.ndarray) -> float:
    """Intersection-over-union for two convex quadrilaterals."""
    p1 = poly1.astype(np.float32).reshape(4, 2)
    p2 = poly2.astype(np.float32).reshape(4, 2)
    _, inter = cv2.intersectConvexConvex(p1, p2, handleNested=True)
    if inter is None:
        return 0.0
    area_i = cv2.contourArea(inter)
    area_u = cv2.contourArea(p1) + cv2.contourArea(p2) - area_i
    return area_i / area_u if area_u > 0 else 0.0


def bbox_iou(a: np.ndarray, b: np.ndarray) -> float:
    """Intersection-over-union for two axis-aligned bounding boxes [x1,y1,x2,y2]."""
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    if x2 <= x1 or y2 <= y1:
        return 0.0
    area_i = (x2 - x1) * (y2 - y1)
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return area_i / (area_a + area_b - area_i)


def evaluate(
    src_name: str,
    corners: np.ndarray,
    gt_entry,
    orig_h: int,
    orig_w: int,
) -> tuple[bool, float | None, float | None, float]:
    """
    Compare detected corners against ground truth.

    source_1 / source_3  →  mean corner error in pixels + polygon IoU
                             correct if mean error < 1% of the longer image side

    source_2             →  bounding-box IoU only
                             correct if IoU >= IOU_THRESHOLD

    Returns (correct, mean_corner_err, max_corner_err, iou).
    Corner errors are None for source_2 which only has bounding boxes.
    """
    if src_name in ("source_1", "source_3"):
        errs = np.linalg.norm(corners - gt_entry, axis=1)
        mean_err = float(errs.mean())
        max_err = float(errs.max())
        iou = polygon_iou(corners, gt_entry)
        thresh_px = max(orig_h, orig_w) / 100
        return mean_err < thresh_px, mean_err, max_err, iou

    else:  # source_2 — bounding box only
        detected_bbox = np.array(
            [
                corners[:, 0].min(),
                corners[:, 1].min(),
                corners[:, 0].max(),
                corners[:, 1].max(),
            ],
            dtype=np.float32,
        )
        best_iou = max(bbox_iou(detected_bbox, b) for b in gt_entry)
        return best_iou >= IOU_THRESHOLD, None, None, best_iou


# ── Main loop ──────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    gt_lookup = load_ground_truth(BASE)

    stats = {
        src: {
            "total": 0,
            "successful": 0,
            "no_grid": 0,
            "failed": 0,
            "no_gt": 0,
            "correct": 0,
            "corner_err": [],
            "max_err": [],
            "ious": [],
        }
        for src in SOURCES
    }

    for src in SOURCES:
        img_dir = BASE / src / "images"
        if not img_dir.exists():
            continue

        for f in sorted(img_dir.iterdir()):
            if f.suffix.lower() not in IMG_EXTS:
                continue

            stats[src]["total"] += 1
            gt_entry = gt_lookup.get((src, f.name))

            # Load image and capture size
            img = load(str(f))
            orig_h, orig_w = img.shape[:2]

            # Preprocess and detect grid contour
            proc = preprocess(img)
            grid = detect_grid(proc)

            if grid is None:
                stats[src]["no_grid"] += 1
                print(f"  NO GRID: {src}/{f.name}")
                continue

            try:
                # Warp detected grid to a flat GRID_SIZE × GRID_SIZE square

                warped, corners = straighten(img, grid)

                # Fix orientation after warp
                orientation = Image.open(str(f)).getexif().get(274)
                if orientation == 6:
                    warped = cv2.rotate(warped, cv2.ROTATE_90_COUNTERCLOCKWISE)
                elif orientation == 8:
                    warped = cv2.rotate(warped, cv2.ROTATE_90_CLOCKWISE)
                elif orientation == 3:
                    warped = cv2.rotate(warped, cv2.ROTATE_180)

                warped_thresh, warped_clean = binarize_warped(warped, mode=THRESH_MODE)

                # GT corners for sources with polygon GT (source_2 uses bbox so skip corner panel GT)
                gt_corners = gt_entry if src in ("source_1", "source_3") else None

                save_debug_image(
                    src, f.stem, img, proc, grid, corners, gt_corners, warped_thresh, warped_clean
                )

                if gt_entry is not None:
                    correct, mean_err, max_err, iou = evaluate(
                        src,
                        corners,
                        gt_entry,
                        orig_h,
                        orig_w,
                    )
                    stats[src]["ious"].append(iou)
                    if mean_err is not None:
                        stats[src]["corner_err"].append(mean_err)
                        stats[src]["max_err"].append(max_err)
                    if correct:
                        stats[src]["correct"] += 1
                        save_cells(warped_clean, CELLS_OUT / src / f.stem)
                else:
                    # No ground truth — save cells anyway, skip accuracy tracking
                    stats[src]["no_gt"] += 1
                    save_cells(warped_clean, CELLS_OUT / src / f.stem)

                stats[src]["successful"] += 1

            except Exception as e:
                stats[src]["failed"] += 1
                print(f"  FAILED: {src}/{f.name}  ({e})")

    # ── Accuracy summary ───────────────────────────────────────────────────────

    W = 110
    print(f"\n{'=' * W}")
    print("ACCURACY SUMMARY")
    print(f"{'=' * W}")

    header = (
        f"{'Source':<12} {'Total':>6} {'OK':>6} {'NoGrid':>7} {'Fail':>5} {'NoGT':>5}  "
        f"{'Correct':>7} {'%Corr':>7}  {'MeanCornerErr':>14} {'MaxCornerErr':>13} {'MeanIoU':>8}"
    )
    print(header)
    print(f"{'-' * W}")

    for src in SOURCES:
        s = stats[src]
        n_ce = len(s["corner_err"])
        correct = s["correct"]
        total_gt = len(s["ious"]) + s["no_gt"]

        pct = f"{correct / max(total_gt, 1) * 100:>6.1f}%" if total_gt else "      —"
        mean_ce = f"{np.mean(s['corner_err']):>8.2f}px" if n_ce else "         —"
        max_ce = f"{np.mean(s['max_err']):>8.2f}px" if n_ce else "         —"
        mean_iou = f"{np.mean(s['ious']):>7.4f}" if s["ious"] else "       —"

        print(
            f"{src:<12} {s['total']:>6} {s['successful']:>6} {s['no_grid']:>7} "
            f"{s['failed']:>5} {s['no_gt']:>5}  {correct:>7} {pct:>7}  "
            f"{mean_ce:>14} {max_ce:>13} {mean_iou:>8}"
        )

    print(f"{'=' * W}")
    print(
        f"  Thresholds : CornerErr < 1/100 of max(h,w) for source_1/3  |  IoU >= {IOU_THRESHOLD} for source_2"
    )
    print(
        "  CornerErr  : mean Euclidean distance per corner (detected vs ground truth, original pixel space)"
    )
    print("  IoU        : polygon IoU for source_1/3,  bounding-box IoU for source_2")
    print("  %Correct   : fraction of images with ground truth that pass the threshold")
    print(f"{'=' * W}")
