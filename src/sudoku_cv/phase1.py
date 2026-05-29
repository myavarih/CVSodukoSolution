from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np


@dataclass
class Phase1Result:
    source_path: Path
    success: bool
    message: str
    original: np.ndarray | None = None
    preprocessed: np.ndarray | None = None
    grid_contour: np.ndarray | None = None
    warped: np.ndarray | None = None
    cells: list[np.ndarray] | None = None


class SudokuDetectionError(RuntimeError):
    pass


class SudokuGridExtractor:
    def __init__(self, warp_size: int = 450) -> None:
        self.warp_size = warp_size

    def extract(self, image: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[np.ndarray]]:
        original = image.copy()
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (7, 7), 0)
        thresh = cv2.adaptiveThreshold(
            blur,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV,
            11,
            2,
        )

        kernel = np.ones((3, 3), np.uint8)
        cleaned = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel, iterations=2)
        edges = cv2.Canny(cleaned, 50, 150)

        contour = self._find_board_contour(cleaned, edges)
        warped = self._warp_board(original, contour)
        cells = self._split_cells(warped)
        return cleaned, contour, warped, cells

    def _find_board_contour(self, cleaned: np.ndarray, edges: np.ndarray) -> np.ndarray:
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            raise SudokuDetectionError("No contours found")

        best = None
        best_area = 0.0
        for contour in sorted(contours, key=cv2.contourArea, reverse=True):
            area = cv2.contourArea(contour)
            if area < best_area:
                continue
            perimeter = cv2.arcLength(contour, True)
            approx = cv2.approxPolyDP(contour, 0.02 * perimeter, True)
            if len(approx) == 4:
                x, y, w, h = cv2.boundingRect(approx)
                ratio = w / float(h)
                if 0.75 <= ratio <= 1.33:
                    best = approx
                    best_area = area

        if best is None:
            largest = max(contours, key=cv2.contourArea)
            rect = cv2.minAreaRect(largest)
            box = cv2.boxPoints(rect)
            best = np.int32(box).reshape(-1, 1, 2)

        return best

    def _warp_board(self, image: np.ndarray, contour: np.ndarray) -> np.ndarray:
        pts = contour.reshape(4, 2).astype(np.float32)
        ordered = self._order_points(pts)
        destination = np.array(
            [
                [0, 0],
                [self.warp_size - 1, 0],
                [self.warp_size - 1, self.warp_size - 1],
                [0, self.warp_size - 1],
            ],
            dtype=np.float32,
        )
        matrix = cv2.getPerspectiveTransform(ordered, destination)
        return cv2.warpPerspective(image, matrix, (self.warp_size, self.warp_size))

    def _split_cells(self, warped: np.ndarray) -> list[np.ndarray]:
        gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
        step = gray.shape[0] // 9
        cells: list[np.ndarray] = []
        for row in range(9):
            for col in range(9):
                y1 = row * step
                y2 = (row + 1) * step if row < 8 else gray.shape[0]
                x1 = col * step
                x2 = (col + 1) * step if col < 8 else gray.shape[1]
                cells.append(gray[y1:y2, x1:x2])
        return cells

    @staticmethod
    def _order_points(points: np.ndarray) -> np.ndarray:
        rect = np.zeros((4, 2), dtype=np.float32)
        s = points.sum(axis=1)
        rect[0] = points[np.argmin(s)]
        rect[2] = points[np.argmax(s)]
        diff = np.diff(points, axis=1)
        rect[1] = points[np.argmin(diff)]
        rect[3] = points[np.argmax(diff)]
        return rect


def process_image(path: Path, extractor: SudokuGridExtractor) -> Phase1Result:
    image = cv2.imread(str(path))
    if image is None:
        return Phase1Result(path, False, "Could not read image")

    try:
        preprocessed, contour, warped, cells = extractor.extract(image)
        return Phase1Result(
            source_path=path,
            success=True,
            message="OK",
            original=image,
            preprocessed=preprocessed,
            grid_contour=contour,
            warped=warped,
            cells=cells,
        )
    except Exception as exc:  # keep batch processing resilient
        return Phase1Result(path, False, str(exc), original=image)


def save_result(result: Phase1Result, output_dir: Path, save_cells: bool = True) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = result.source_path.stem
    if result.original is not None:
        cv2.imwrite(str(output_dir / f"{stem}_original.jpg"), result.original)
    if result.preprocessed is not None:
        cv2.imwrite(str(output_dir / f"{stem}_preprocessed.png"), result.preprocessed)
    if result.warped is not None:
        cv2.imwrite(str(output_dir / f"{stem}_warped.jpg"), result.warped)
    if save_cells and result.cells:
        cells_dir = output_dir / f"{stem}_cells"
        cells_dir.mkdir(parents=True, exist_ok=True)
        for idx, cell in enumerate(result.cells, start=1):
            cv2.imwrite(str(cells_dir / f"cell_{idx:02d}.png"), cell)


def iter_image_paths(path: Path) -> Iterable[Path]:
    if path.is_file():
        yield path
        return
    for suffix in ("*.jpg", "*.jpeg", "*.png", "*.bmp", "*.tif", "*.tiff"):
        yield from path.rglob(suffix)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Phase 1 Sudoku grid extraction")
    parser.add_argument("input", type=Path, help="Image file or directory of Sudoku photos")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/phase1"),
        help="Directory for debug artifacts",
    )
    parser.add_argument(
        "--no-save-cells",
        action="store_true",
        help="Skip writing the 81 cell crops",
    )
    return parser


def main() -> int:
    args = build_arg_parser().parse_args()
    extractor = SudokuGridExtractor()
    paths = list(iter_image_paths(args.input))
    if not paths:
        raise SystemExit(f"No images found at {args.input}")

    successes = 0
    failures = 0
    for path in paths:
        result = process_image(path, extractor)
        status = "OK" if result.success else "FAIL"
        print(f"[{status}] {path.name}: {result.message}")
        if result.success:
            successes += 1
            if args.output_dir:
                save_result(result, args.output_dir / path.stem, save_cells=not args.no_save_cells)
        else:
            failures += 1

    print(f"Processed {len(paths)} images: {successes} succeeded, {failures} failed")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
