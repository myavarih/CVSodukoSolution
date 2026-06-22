from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import torch

from clean.phase1.main import detect_grid, load, preprocess, straighten
from clean.phase2.config import STAGE2_MODEL_PATH
from clean.phase2.model_builder import CombinedSudokuModel, FeatureExtractor
from clean.phase3.solver_utils import solve_sudoku


GRID_SIZE = 252
CELL_SIZE = GRID_SIZE // 9
SPLIT_PADDING = (3, 3)


@dataclass
class PipelineResult:
    original: np.ndarray
    preprocessed: np.ndarray
    warped: np.ndarray
    cells: np.ndarray
    batch: np.ndarray
    predictions: np.ndarray
    board: np.ndarray
    solved: np.ndarray | None
    overlay: np.ndarray | None
    error: str | None = None


def load_digit_model(model_path: str | Path | None = STAGE2_MODEL_PATH, device: Optional[torch.device] = None) -> torch.nn.Module:
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_path = Path(model_path) if model_path is not None else Path(STAGE2_MODEL_PATH)
    model = CombinedSudokuModel(FeatureExtractor(), FeatureExtractor())
    state = torch.load(model_path, map_location=device)
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model


def split_cells(img: np.ndarray, reshape: tuple[int, int] | None = None) -> list[list[np.ndarray]]:
    height = img.shape[0] // 9
    width = img.shape[1] // 9
    cells: list[list[np.ndarray]] = []

    for r in range(9):
        row: list[np.ndarray] = []
        ymin = r * height + SPLIT_PADDING[1]
        ymax = (r + 1) * height - SPLIT_PADDING[1]
        for c in range(9):
            xmin = c * width + SPLIT_PADDING[0]
            xmax = (c + 1) * width - SPLIT_PADDING[0]
            cell = img[ymin:ymax, xmin:xmax]
            if reshape is not None:
                cell = cv2.resize(cell, reshape)
            row.append(cell)
        cells.append(row)

    return cells


def _cell_to_tensor(cell: np.ndarray) -> torch.Tensor:
    cell = np.asarray(cell)
    if cell.ndim == 3:
        cell = cv2.cvtColor(cell, cv2.COLOR_BGR2GRAY)
    cell = 255 - cell
    cell = cell.astype(np.float32) / 255.0
    return torch.from_numpy(cell).unsqueeze(0).unsqueeze(0)


def cells_to_batch(cells: list[list[np.ndarray]]) -> np.ndarray:
    tensors = [_cell_to_tensor(cell).numpy() for row in cells for cell in row]
    return np.concatenate(tensors, axis=0)


def predict_board(cells: list[list[np.ndarray]], model: torch.nn.Module, device: Optional[torch.device] = None) -> tuple[np.ndarray, np.ndarray]:
    device = device or next(model.parameters()).device
    batch = torch.cat([_cell_to_tensor(cell) for row in cells for cell in row], dim=0).to(device)

    with torch.no_grad():
        logits = model(batch)
        preds = torch.argmax(logits, dim=1).cpu().numpy()

    board = preds.reshape(9, 9)
    predictions = preds.reshape(9, 9)
    board[board == 10] = 0
    preds[preds == 10] = 0

    board = preds.reshape(9, 9)

    return board, board.copy()


def _overlay_solution(warped: np.ndarray, board: np.ndarray, solved: np.ndarray) -> np.ndarray:
    overlay = warped.copy()
    if overlay.ndim == 2:
        overlay = cv2.cvtColor(overlay, cv2.COLOR_GRAY2BGR)

    for r in range(9):
        for c in range(9):
            if board[r, c] != 0:
                continue
            value = int(solved[r, c])
            if value == 0:
                continue

            center_x = c * CELL_SIZE + CELL_SIZE // 2
            center_y = r * CELL_SIZE + CELL_SIZE // 2

            text = str(value)
            font = cv2.FONT_HERSHEY_SIMPLEX
            scale = 0.5
            thickness = 1
            (tw, th), _ = cv2.getTextSize(text, font, scale, thickness)
            org = (int(center_x - tw / 2), int(center_y + th / 2))
            cv2.putText(overlay, text, org, font, scale, (0, 128, 255), thickness, cv2.LINE_AA)

    return overlay


def run_pipeline(image_path: str | Path, model_path: str | Path | None = STAGE2_MODEL_PATH) -> PipelineResult:
    error = None
    original = load(str(image_path))
    preprocessed = preprocess(original)
    grid = detect_grid(preprocessed)
    if grid is None:
        empty = np.empty((0, 0), dtype=object)
        return PipelineResult(original, preprocessed, preprocessed, empty, np.empty((0, 0), dtype=np.float32), np.empty((0, 0), dtype=int), np.empty((0, 0), dtype=int), None, None, "Could not detect a Sudoku grid")

    warped, corners = straighten(original, grid)
    if warped.ndim == 3:
        warped_for_split = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
    else:
        warped_for_split = warped

    cells = split_cells(warped_for_split, reshape=(28, 28))
    model = load_digit_model(model_path)
    batch = cells_to_batch(cells)
    board, predictions = predict_board(cells, model)
    solved = None
    overlay = None
    try:
        solved = solve_sudoku(board)
        overlay = _overlay_solution(warped, board, solved)
    except Exception as exc:
        error = str(exc)

    return PipelineResult(
        original=original,
        preprocessed=preprocessed,
        warped=warped,
        cells=np.array(cells, dtype=object),
        batch=batch,
        predictions=predictions,
        board=board,
        solved=solved,
        overlay=overlay,
        error=error,
    )
