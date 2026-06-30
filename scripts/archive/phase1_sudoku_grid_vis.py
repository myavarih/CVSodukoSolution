from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np


EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


class SudokuDetectionError(RuntimeError):
    pass


class SudokuGridExtractor:
    def __init__(self, warp_size: int = 450) -> None:
        self.warp_size = warp_size

    def extract(
        self, image: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[np.ndarray]]:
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


def iter_image_paths(path: Path) -> list[Path]:
    if path.is_file():
        return [path]
    paths: list[Path] = []
    for suffix in ("*.jpg", "*.jpeg", "*.png", "*.bmp", "*.tif", "*.tiff"):
        paths.extend(path.rglob(suffix))
    return sorted(paths)


def resize_panel(image: np.ndarray, size: int = 360) -> np.ndarray:
    return cv2.resize(image, (size, size))


def build_overlay(image: np.ndarray, contour: np.ndarray) -> np.ndarray:
    overlay = image.copy()
    cv2.drawContours(overlay, [contour], -1, (0, 0, 255), 3)
    cv2.drawContours(overlay, contour, -1, (0, 255, 0), 1)
    return overlay


def build_contact_sheet(
    original: np.ndarray,
    cleaned: np.ndarray,
    contour_overlay: np.ndarray,
    warped: np.ndarray,
) -> np.ndarray:
    original_panel = resize_panel(original)
    cleaned_panel = resize_panel(cv2.cvtColor(cleaned, cv2.COLOR_GRAY2BGR))
    overlay_panel = resize_panel(contour_overlay)
    warped_panel = resize_panel(warped)

    panels = [original_panel, cleaned_panel, overlay_panel, warped_panel]
    widths = [panel.shape[1] for panel in panels]
    title_h = 30
    title_bar = np.zeros((title_h, sum(widths), 3), dtype=np.uint8)
    titles = ["Original", "Preprocessed", "Contours", "Warped Grid"]

    x = 0
    for title, panel in zip(titles, panels):
        text_size = cv2.getTextSize(title, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)[0]
        text_x = x + (panel.shape[1] - text_size[0]) // 2
        cv2.putText(
            title_bar,
            title,
            (text_x, 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        x += panel.shape[1]

    return np.vstack([title_bar, np.hstack(panels)])


def process_image(
    path: Path, extractor: SudokuGridExtractor
) -> tuple[bool, str, np.ndarray | None]:
    image = cv2.imread(str(path))
    if image is None:
        return False, "Could not read image", None

    try:
        cleaned, contour, warped, _ = extractor.extract(image)
        overlay = build_overlay(image, contour)
        out = build_contact_sheet(image, cleaned, overlay, warped)
        return True, "OK", out
    except Exception as exc:  # keep batch runs resilient
        return False, str(exc), image


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Visualize Sudoku contour detection and grid extraction"
    )
    parser.add_argument("input", type=Path, help="Image file or directory of Sudoku photos")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/derived/phase1/debug_steps/sudoku_grid_vis"),
        help="Directory for the visualization outputs",
    )
    parser.add_argument(
        "--show-cells",
        action="store_true",
        help="Also save the 81 warped cell crops for each successful image",
    )
    return parser


def save_cells(warped: np.ndarray, output_dir: Path, stem: str) -> None:
    gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
    step = gray.shape[0] // 9
    cells_dir = output_dir / f"{stem}_cells"
    cells_dir.mkdir(parents=True, exist_ok=True)

    idx = 1
    for row in range(9):
        for col in range(9):
            y1 = row * step
            y2 = (row + 1) * step if row < 8 else gray.shape[0]
            x1 = col * step
            x2 = (col + 1) * step if col < 8 else gray.shape[1]
            cv2.imwrite(str(cells_dir / f"cell_{idx:02d}.png"), gray[y1:y2, x1:x2])
            idx += 1


def main() -> int:
    args = build_arg_parser().parse_args()
    extractor = SudokuGridExtractor()
    paths = iter_image_paths(args.input)
    if not paths:
        raise SystemExit(f"No images found at {args.input}")

    args.output_dir.mkdir(parents=True, exist_ok=True)

    success_count = 0
    failure_count = 0
    for path in paths:
        ok, message, panel = process_image(path, extractor)
        status = "OK" if ok else "FAIL"
        print(f"[{status}] {path.name}: {message}")

        if panel is None:
            failure_count += 1
            continue

        out_path = args.output_dir / f"{path.stem}_sudoku_grid_vis.jpg"
        cv2.imwrite(str(out_path), panel)

        if ok and args.show_cells:
            image = cv2.imread(str(path))
            if image is not None:
                _, _, warped, _ = extractor.extract(image)
                save_cells(warped, args.output_dir, path.stem)

        if ok:
            success_count += 1
        else:
            failure_count += 1

    print(f"Done. {success_count} succeeded, {failure_count} failed -> {args.output_dir}")
    return 0 if failure_count == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
