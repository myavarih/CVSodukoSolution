from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np

from src.exceptions import InvalidBoardError, UnsolvableSudokuError


Board = np.ndarray


def normalize_board(board: Sequence[Sequence[int]] | np.ndarray) -> Board:
    arr = np.asarray(board, dtype=int)
    if arr.shape != (9, 9):
        raise InvalidBoardError(f"Expected a 9x9 board, got shape {arr.shape}")
    return arr.copy()


def is_valid_placement(board: Board, row: int, col: int, value: int) -> bool:
    if value == 0:
        return True
    if value < 0 or value > 9:
        return False

    row_vals = board[row, :]
    col_vals = board[:, col]
    if value in row_vals:
        return False
    if value in col_vals:
        return False

    r0 = (row // 3) * 3
    c0 = (col // 3) * 3
    if value in board[r0 : r0 + 3, c0 : c0 + 3]:
        return False
    return True


def find_empty_cell(board: Board) -> Optional[Tuple[int, int]]:
    empty = np.argwhere(board == 0)
    if empty.size == 0:
        return None
    return tuple(empty[0])  # type: ignore[return-value]


def candidate_values(board: Board, row: int, col: int) -> List[int]:
    if board[row, col] != 0:
        return []
    used = (
        set(board[row, :])
        | set(board[:, col])
        | set(
            board[(row // 3) * 3 : (row // 3) * 3 + 3, (col // 3) * 3 : (col // 3) * 3 + 3].ravel()
        )
    )
    return [value for value in range(1, 10) if value not in used]


def _select_next_cell(board: Board) -> Optional[Tuple[int, int, List[int]]]:
    best: Optional[Tuple[int, int, List[int]]] = None
    for row, col in np.argwhere(board == 0):
        candidates = candidate_values(board, int(row), int(col))
        if not candidates:
            return int(row), int(col), []
        if best is None or len(candidates) < len(best[2]):
            best = (int(row), int(col), candidates)
            if len(candidates) == 1:
                break
    return best


def solve_sudoku(board: Sequence[Sequence[int]] | np.ndarray) -> np.ndarray:
    grid = normalize_board(board)
    if np.any((grid < 0) | (grid > 9)):
        raise InvalidBoardError("Sudoku values must be in range 0..9")

    for row in range(9):
        for col in range(9):
            value = int(grid[row, col])
            if value != 0:
                grid[row, col] = 0
                if not is_valid_placement(grid, row, col, value):
                    raise InvalidBoardError(f"Inconsistent clue at ({row}, {col}) = {value}")
                grid[row, col] = value

    def backtrack() -> bool:
        next_cell = _select_next_cell(grid)
        if next_cell is None:
            return True
        row, col, candidates = next_cell
        if not candidates:
            return False
        for value in candidates:
            grid[row, col] = value
            if backtrack():
                return True
            grid[row, col] = 0
        return False

    if not backtrack():
        raise UnsolvableSudokuError("Sudoku grid is unsolvable")
    return grid.copy()


def solve_multiple(boards: Iterable[Sequence[Sequence[int]] | np.ndarray]) -> List[np.ndarray]:
    return [solve_sudoku(board) for board in boards]
