from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from .solver_utils import solve_sudoku


def _load_board(path: Path) -> np.ndarray:
    suffix = path.suffix.lower()
    if suffix == ".npy":
        return np.load(path)
    return np.loadtxt(path, dtype=int)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Solve a 9x9 Sudoku grid with backtracking"
    )
    parser.add_argument(
        "input", type=Path, help="Path to a .txt, .csv, or .npy board file"
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Optional output path for the solved grid",
    )
    args = parser.parse_args()

    board = _load_board(args.input)
    solved = solve_sudoku(board)

    if args.output is None:
        print(solved)
    elif args.output.suffix.lower() == ".npy":
        np.save(args.output, solved)
    else:
        np.savetxt(args.output, solved, fmt="%d")


if __name__ == "__main__":
    main()
