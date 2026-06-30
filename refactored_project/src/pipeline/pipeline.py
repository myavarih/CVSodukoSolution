from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import torch
from PIL import Image

from src.grid_extraction.main import (
    CELL_SIZE,
    GRID_SIZE,
    THRESH_MODE,
    binarize_warped,
    detect_grid,
    load,
    preprocess,
    straighten,
)
from src.digit_recognition.config import STAGE2_MODEL_PATH
from src.digit_recognition.model_builder import CombinedSudokuModel, FeatureExtractor
from src.solver.solver_utils import solve_sudoku
from src.exceptions import (
    GridNotFoundError,
    PerspectiveTransformError,
    UnsolvableSudokuError,
    InvalidBoardError,
)

# Fixed warp destination corners — matches straighten() exactly.
OVERLAY_COLOR = (0, 100, 0)  # BGR — dark green; change here to restyle both overlays

_WARP_DST = np.array(
    [
        [0, 0],
        [GRID_SIZE - 1, 0],
        [GRID_SIZE - 1, GRID_SIZE - 1],
        [0, GRID_SIZE - 1],
    ],
    dtype=np.float32,
)


@dataclass
class PipelineResult:
    original: np.ndarray
    preprocessed: np.ndarray | None
    warped: np.ndarray | None
    warped_thresh: np.ndarray | None
    warped_clean: np.ndarray | None
    corners: np.ndarray | None  # detected corners in original image space
    cells: np.ndarray | None  # (9, 9, CELL_SIZE, CELL_SIZE) uint8
    batch: np.ndarray | None  # (81, 1, CELL_SIZE, CELL_SIZE) float32
    predictions: np.ndarray | None  # (9, 9) int
    confidences: np.ndarray | None  # (9, 9, NUM_CLASSES) float32
    board: np.ndarray | None
    solved: np.ndarray | None
    overlay: np.ndarray | None  # solution on warped grid
    overlay_original: np.ndarray | None  # solution projected back to original image
    exif_orientation: int | None
    error: str | None = None


def load_digit_model(
    model_path: str | Path | None = STAGE2_MODEL_PATH,
    device: Optional[torch.device] = None,
) -> torch.nn.Module:
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_path = Path(model_path) if model_path is not None else Path(STAGE2_MODEL_PATH)
    if not model_path.exists():
        raise FileNotFoundError(f"Model weights not found: {model_path}")
    model = CombinedSudokuModel(FeatureExtractor(), FeatureExtractor())
    state = torch.load(model_path, map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model


def split_cells(img: np.ndarray) -> list[list[np.ndarray]]:
    """
    Extract 81 cells from a GRID_SIZE×GRID_SIZE warped grid image.
    Matches phase 1's save_cells exactly: no padding, CELL_SIZE×CELL_SIZE crops.
    """
    cells: list[list[np.ndarray]] = []
    for r in range(9):
        row: list[np.ndarray] = []
        for c in range(9):
            cell = img[r * CELL_SIZE : (r + 1) * CELL_SIZE, c * CELL_SIZE : (c + 1) * CELL_SIZE]
            if cell.shape[:2] != (CELL_SIZE, CELL_SIZE):
                cell = cv2.resize(cell, (CELL_SIZE, CELL_SIZE))
            row.append(cell)
        cells.append(row)
    return cells


def _cell_to_tensor(cell: np.ndarray) -> torch.Tensor:
    """
    Convert a uint8 cell from warped_clean (already inverted: ink=high, bg=low)
    to a (1, 1, H, W) float32 tensor in [0, 1]. No re-inversion applied.
    """
    arr = np.asarray(cell, dtype=np.float32) / 255.0
    return torch.from_numpy(arr).unsqueeze(0).unsqueeze(0)


def cells_to_batch(cells: list[list[np.ndarray]]) -> np.ndarray:
    tensors = [_cell_to_tensor(cell).numpy() for row in cells for cell in row]
    return np.concatenate(tensors, axis=0)


def predict_board(
    cells: list[list[np.ndarray]],
    model: torch.nn.Module,
    device: Optional[torch.device] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Returns:
        board:       (9, 9) int, 0=empty, 1-9=digit
        confidences: (9, 9, NUM_CLASSES) float32 softmax probabilities
    """
    device = device or next(model.parameters()).device
    batch = torch.cat([_cell_to_tensor(c) for row in cells for c in row], dim=0).to(device)

    with torch.no_grad():
        logits = model(batch)
        probs = torch.softmax(logits, dim=1).cpu().numpy()

    preds = np.argmax(probs, axis=1).reshape(9, 9)
    confidences = probs.reshape(9, 9, -1)
    return preds, confidences


def _apply_exif_orientation(
    warped: np.ndarray, image_path: str | Path
) -> tuple[np.ndarray, int | None]:
    """Rotate warped image to match EXIF orientation. Returns (corrected, tag)."""
    try:
        orientation = Image.open(str(image_path)).getexif().get(274)
        if orientation == 6:
            return cv2.rotate(warped, cv2.ROTATE_90_COUNTERCLOCKWISE), orientation
        if orientation == 8:
            return cv2.rotate(warped, cv2.ROTATE_90_CLOCKWISE), orientation
        if orientation == 3:
            return cv2.rotate(warped, cv2.ROTATE_180), orientation
    except Exception:
        pass
    return warped, None


def _overlay_solution(warped: np.ndarray, board: np.ndarray, solved: np.ndarray) -> np.ndarray:
    """Draw solved digits onto the warped (GRID_SIZE×GRID_SIZE) image."""
    overlay = warped.copy()
    if overlay.ndim == 2:
        overlay = cv2.cvtColor(overlay, cv2.COLOR_GRAY2BGR)

    font = cv2.FONT_HERSHEY_SIMPLEX
    for r in range(9):
        for c in range(9):
            if board[r, c] != 0:
                continue
            value = int(solved[r, c])
            if value == 0:
                continue
            cx = c * CELL_SIZE + CELL_SIZE // 2
            cy = r * CELL_SIZE + CELL_SIZE // 2
            text = str(value)
            scale, thickness = 0.5, 1
            (tw, th), _ = cv2.getTextSize(text, font, scale, thickness)
            org = (int(cx - tw / 2), int(cy + th / 2))
            cv2.putText(overlay, text, org, font, scale, OVERLAY_COLOR, thickness, cv2.LINE_AA)

    return overlay


def _overlay_solution_on_original(
    original: np.ndarray,
    corners: np.ndarray,
    board: np.ndarray,
    solved: np.ndarray,
    exif_orientation: int | None,
) -> np.ndarray:
    """
    Project the solution back onto the original (un-warped) image.

    Steps:
      1. Render digits on a GRID_SIZE×GRID_SIZE canvas in warped coordinate space.
      2. Un-apply EXIF rotation (if any) to align canvas with the pre-EXIF warp.
      3. Apply the inverse perspective transform to map the canvas into original
         image coordinates.
      4. Composite non-zero canvas pixels over the original image.
    """
    # Reconstruct M from corners (same as straighten() internally).
    M = cv2.getPerspectiveTransform(corners.astype(np.float32), _WARP_DST)
    M_inv = np.linalg.inv(M)

    # ── 1. Render digits on warped canvas ────────────────────────────────────
    canvas = np.zeros((GRID_SIZE, GRID_SIZE, 3), dtype=np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    for r in range(9):
        for c in range(9):
            if board[r, c] != 0:
                continue
            value = int(solved[r, c])
            if value == 0:
                continue
            cx = c * CELL_SIZE + CELL_SIZE // 2
            cy = r * CELL_SIZE + CELL_SIZE // 2
            text = str(value)
            scale, thickness = 0.5, 1
            (tw, th), _ = cv2.getTextSize(text, font, scale, thickness)
            org = (int(cx - tw / 2), int(cy + th / 2))
            # LINE_8 avoids antialiasing gray fringe pixels that become black borders after warp
            cv2.putText(canvas, text, org, font, scale, OVERLAY_COLOR, thickness, cv2.LINE_8)

    # ── 2. Un-apply EXIF rotation ─────────────────────────────────────────────
    # _apply_exif_orientation rotated the warped image; reverse that so M_inv
    # maps canvas back to original (pre-EXIF) image coordinates.
    if exif_orientation == 6:
        canvas = cv2.rotate(canvas, cv2.ROTATE_90_CLOCKWISE)
    elif exif_orientation == 8:
        canvas = cv2.rotate(canvas, cv2.ROTATE_90_COUNTERCLOCKWISE)
    elif exif_orientation == 3:
        canvas = cv2.rotate(canvas, cv2.ROTATE_180)

    # ── 3. Inverse warp canvas → original image space ─────────────────────────
    h, w = original.shape[:2]
    text_in_orig = cv2.warpPerspective(canvas, M_inv, (w, h))

    # ── 4. Composite ──────────────────────────────────────────────────────────
    result = original.copy()
    if result.ndim == 2:
        result = cv2.cvtColor(result, cv2.COLOR_GRAY2BGR)
    mask = text_in_orig.max(axis=2) > 40  # skip near-black warp interpolation artifacts
    result[mask] = text_in_orig[mask]
    return result


def run_pipeline(
    image_path: str | Path,
    model_path: str | Path | None = STAGE2_MODEL_PATH,
    model: torch.nn.Module | None = None,
) -> PipelineResult:
    """
    Full pipeline: load → preprocess → detect → warp → binarize → split →
    predict → solve → overlay.

    All intermediate results stored in PipelineResult for debug display.
    Each step fails gracefully with a descriptive error; later steps are skipped.
    """

    def _partial(**kw) -> PipelineResult:
        defaults = dict(
            original=np.zeros((1, 1, 3), dtype=np.uint8),
            preprocessed=None,
            warped=None,
            warped_thresh=None,
            warped_clean=None,
            corners=None,
            cells=None,
            batch=None,
            predictions=None,
            confidences=None,
            board=None,
            solved=None,
            overlay=None,
            overlay_original=None,
            exif_orientation=None,
            error=None,
        )
        defaults.update(kw)
        return PipelineResult(**defaults)

    # ── Step 1: Load ──────────────────────────────────────────────────────────
    try:
        original = load(str(image_path))
    except Exception as exc:
        return _partial(error=f"Could not read image: {exc}")

    # ── Step 2: Preprocess ────────────────────────────────────────────────────
    try:
        preprocessed = preprocess(original)
    except Exception as exc:
        return _partial(original=original, error=f"Illumination normalization failed: {exc}")

    # ── Step 3: Grid detection ────────────────────────────────────────────────
    grid_contour = detect_grid(preprocessed)
    if grid_contour is None:
        return _partial(
            original=original,
            preprocessed=preprocessed,
            error=(
                "No Sudoku grid detected. Check that the grid is clearly visible, "
                "occupies more than 25% of the image, and lighting is reasonably even."
            ),
        )

    # ── Step 4: Perspective warp ──────────────────────────────────────────────
    try:
        warped, corners = straighten(original, grid_contour)
    except Exception as exc:
        return _partial(
            original=original,
            preprocessed=preprocessed,
            error=f"Perspective correction failed: {exc}",
        )

    # ── Step 5: EXIF orientation ──────────────────────────────────────────────
    warped, exif_orientation = _apply_exif_orientation(warped, image_path)

    # ── Step 6: Binarize (matches phase 1 exactly) ────────────────────────────
    try:
        warped_thresh, warped_clean = binarize_warped(warped, mode=THRESH_MODE)
    except Exception as exc:
        return _partial(
            original=original,
            preprocessed=preprocessed,
            warped=warped,
            corners=corners,
            exif_orientation=exif_orientation,
            error=f"Binarization failed: {exc}",
        )

    # ── Step 7: Cell extraction ───────────────────────────────────────────────
    cells_list = split_cells(warped_clean)
    cells_arr = np.array([[cell for cell in row] for row in cells_list], dtype=np.uint8)
    batch = cells_to_batch(cells_list)

    # ── Step 8: Model ─────────────────────────────────────────────────────────
    try:
        if model is None:
            model = load_digit_model(model_path)
    except Exception as exc:
        return _partial(
            original=original,
            preprocessed=preprocessed,
            warped=warped,
            warped_thresh=warped_thresh,
            warped_clean=warped_clean,
            corners=corners,
            cells=cells_arr,
            batch=batch,
            exif_orientation=exif_orientation,
            error=f"Model loading failed: {exc}",
        )

    # ── Step 9: Predict digits ────────────────────────────────────────────────
    try:
        board, confidences = predict_board(cells_list, model)
    except Exception as exc:
        return _partial(
            original=original,
            preprocessed=preprocessed,
            warped=warped,
            warped_thresh=warped_thresh,
            warped_clean=warped_clean,
            corners=corners,
            cells=cells_arr,
            batch=batch,
            exif_orientation=exif_orientation,
            error=f"Digit recognition failed: {exc}",
        )

    # ── Step 10: Solve ────────────────────────────────────────────────────────
    solved = overlay = overlay_original = None
    error = None
    try:
        solved = solve_sudoku(board)
        overlay = _overlay_solution(warped, board, solved)
        overlay_original = _overlay_solution_on_original(
            original, corners, board, solved, exif_orientation
        )
    except (UnsolvableSudokuError, InvalidBoardError) as exc:
        error = (
            f"Solver failed: {exc}. "
            "The predicted board may contain recognition errors — "
            "check the cell crops and confidence scores."
        )
    except Exception as exc:
        error = f"Solver unexpected error: {exc}"

    return PipelineResult(
        original=original,
        preprocessed=preprocessed,
        warped=warped,
        warped_thresh=warped_thresh,
        warped_clean=warped_clean,
        corners=corners,
        cells=cells_arr,
        batch=batch,
        predictions=board,
        confidences=confidences,
        board=board,
        solved=solved,
        overlay=overlay,
        overlay_original=overlay_original,
        exif_orientation=exif_orientation,
        error=error,
    )
