from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


CURATED = Path("data/curated/phase1/sudoku/train")
OUT = Path("data/derived/phase1/debug_steps/hough_grid_vis")
SOURCES = ["source_1", "source_2", "source_3"]
EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif"}

CLAHE_CLIP = 2.0
CLAHE_TILE = (8, 8)
LOW, HIGH = 100, 170
HOUGH_THRESHOLD = 120
MIN_LINE_LENGTH = 120
MAX_LINE_GAP = 12
ANGLE_TOL = 15.0


def line_angle_degrees(x1: int, y1: int, x2: int, y2: int) -> float:
    angle = np.degrees(np.arctan2(y2 - y1, x2 - x1))
    return abs(angle)


def classify_lines(
    lines: np.ndarray | None,
) -> tuple[list[tuple[int, int, int, int]], list[tuple[int, int, int, int]]]:
    horizontals: list[tuple[int, int, int, int]] = []
    verticals: list[tuple[int, int, int, int]] = []
    if lines is None:
        return horizontals, verticals

    for line in lines.reshape(-1, 4):
        x1, y1, x2, y2 = map(int, line)
        angle = line_angle_degrees(x1, y1, x2, y2)
        if angle <= ANGLE_TOL or angle >= 180.0 - ANGLE_TOL:
            horizontals.append((x1, y1, x2, y2))
        elif abs(angle - 90.0) <= ANGLE_TOL:
            verticals.append((x1, y1, x2, y2))
    return horizontals, verticals


def draw_lines(
    image: np.ndarray, lines: list[tuple[int, int, int, int]], color: tuple[int, int, int]
) -> np.ndarray:
    vis = image.copy()
    for x1, y1, x2, y2 in lines:
        cv2.line(vis, (x1, y1), (x2, y2), color, 2)
    return vis


def build_quad_from_lines(
    horizontals: list[tuple[int, int, int, int]],
    verticals: list[tuple[int, int, int, int]],
) -> np.ndarray | None:
    if not horizontals or not verticals:
        return None

    ys = np.array([y for line in horizontals for y in (line[1], line[3])], dtype=np.float32)
    xs = np.array([x for line in verticals for x in (line[0], line[2])], dtype=np.float32)
    if len(xs) < 2 or len(ys) < 2:
        return None

    top = float(np.min(ys))
    bottom = float(np.max(ys))
    left = float(np.min(xs))
    right = float(np.max(xs))

    if right - left < 50 or bottom - top < 50:
        return None

    return np.array(
        [[left, top], [right, top], [right, bottom], [left, bottom]],
        dtype=np.float32,
    )


def order_points(points: np.ndarray) -> np.ndarray:
    rect = np.zeros((4, 2), dtype=np.float32)
    s = points.sum(axis=1)
    rect[0] = points[np.argmin(s)]
    rect[2] = points[np.argmax(s)]
    diff = np.diff(points, axis=1)
    rect[1] = points[np.argmin(diff)]
    rect[3] = points[np.argmax(diff)]
    return rect


def warp_board(image: np.ndarray, quad: np.ndarray, size: int = 450) -> np.ndarray:
    ordered = order_points(quad)
    dst = np.array(
        [[0, 0], [size - 1, 0], [size - 1, size - 1], [0, size - 1]],
        dtype=np.float32,
    )
    matrix = cv2.getPerspectiveTransform(ordered, dst)
    return cv2.warpPerspective(image, matrix, (size, size))


def resize_panel(image: np.ndarray, size: int = 360) -> np.ndarray:
    return cv2.resize(image, (size, size))


def process_image(path: Path) -> tuple[bool, str, np.ndarray | None]:
    img = cv2.imread(str(path))
    if img is None:
        return False, "Could not read image", None

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=CLAHE_CLIP, tileGridSize=CLAHE_TILE)
    enhanced = clahe.apply(gray)
    edges = cv2.Canny(enhanced, LOW, HIGH)

    lines = cv2.HoughLinesP(
        edges,
        1,
        np.pi / 180.0,
        threshold=HOUGH_THRESHOLD,
        minLineLength=MIN_LINE_LENGTH,
        maxLineGap=MAX_LINE_GAP,
    )
    horizontals, verticals = classify_lines(lines)
    quad = build_quad_from_lines(horizontals, verticals)
    if quad is None:
        return False, "No board quadrilateral found from Hough lines", img

    overlay = img.copy()
    for x1, y1, x2, y2 in horizontals:
        cv2.line(overlay, (x1, y1), (x2, y2), (0, 255, 0), 2)
    for x1, y1, x2, y2 in verticals:
        cv2.line(overlay, (x1, y1), (x2, y2), (255, 0, 0), 2)
    cv2.polylines(overlay, [np.int32(quad)], True, (0, 0, 255), 3)

    try:
        warped = warp_board(img, quad)
    except Exception as exc:
        return False, f"Warp failed: {exc}", img

    panels = [
        resize_panel(img),
        resize_panel(cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)),
        resize_panel(overlay),
        resize_panel(warped),
    ]
    out = np.hstack(panels)
    return True, "OK", out


count = 0
failures = 0
for src in SOURCES:
    curated_src = CURATED / src / "images"
    if not curated_src.exists():
        continue
    for f in sorted(curated_src.iterdir()):
        if f.suffix.lower() not in EXT:
            continue

        ok, message, panel = process_image(f)
        status = "OK" if ok else "FAIL"
        print(f"[{status}] {f.name}: {message}")
        if panel is None:
            failures += 1
            continue

        out_dir = OUT / src / "images"
        out_dir.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_dir / f.name), panel)
        count += 1
        if not ok:
            failures += 1

print(f"Done. {count} images -> {OUT} ({failures} failed)")
