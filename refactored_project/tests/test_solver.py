import numpy as np
import pytest

from src.solver.solver_utils import solve_sudoku
from src.exceptions import InvalidBoardError, UnsolvableSudokuError


def test_solve_valid_sudoku():
    # A known valid 9x9 Sudoku puzzle
    puzzle = np.array(
        [
            [5, 3, 0, 0, 7, 0, 0, 0, 0],
            [6, 0, 0, 1, 9, 5, 0, 0, 0],
            [0, 9, 8, 0, 0, 0, 0, 6, 0],
            [8, 0, 0, 0, 6, 0, 0, 0, 3],
            [4, 0, 0, 8, 0, 3, 0, 0, 1],
            [7, 0, 0, 0, 2, 0, 0, 0, 6],
            [0, 6, 0, 0, 0, 0, 2, 8, 0],
            [0, 0, 0, 4, 1, 9, 0, 0, 5],
            [0, 0, 0, 0, 8, 0, 0, 7, 9],
        ]
    )

    expected_solution = np.array(
        [
            [5, 3, 4, 6, 7, 8, 9, 1, 2],
            [6, 7, 2, 1, 9, 5, 3, 4, 8],
            [1, 9, 8, 3, 4, 2, 5, 6, 7],
            [8, 5, 9, 7, 6, 1, 4, 2, 3],
            [4, 2, 6, 8, 5, 3, 7, 9, 1],
            [7, 1, 3, 9, 2, 4, 8, 5, 6],
            [9, 6, 1, 5, 3, 7, 2, 8, 4],
            [2, 8, 7, 4, 1, 9, 6, 3, 5],
            [3, 4, 5, 2, 8, 6, 1, 7, 9],
        ]
    )

    solved = solve_sudoku(puzzle)
    np.testing.assert_array_equal(solved, expected_solution)


def test_unsolvable_sudoku():
    # Sudoku with obvious conflict in the first row
    puzzle = np.zeros((9, 9), dtype=int)
    puzzle[0, 0] = 5
    puzzle[0, 1] = 5

    with pytest.raises(InvalidBoardError):
        solve_sudoku(puzzle)


def test_invalid_shape():
    puzzle = np.zeros((8, 8), dtype=int)
    with pytest.raises(InvalidBoardError):
        solve_sudoku(puzzle)


def test_invalid_values():
    puzzle = np.zeros((9, 9), dtype=int)
    puzzle[0, 0] = 10
    with pytest.raises(InvalidBoardError):
        solve_sudoku(puzzle)
