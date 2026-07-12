from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from .pipeline import run_pipeline


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the full Sudoku pipeline and overlay the solution on the source image"
    )
    parser.add_argument("image", type=Path, help="Input Sudoku image")
    parser.add_argument(
        "-m", "--model", type=Path, default=None, help="Optional digit model path"
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path("phase4_solution_overlay.png"),
        help="Output image path",
    )
    parser.add_argument(
        "--board-output",
        type=Path,
        default=None,
        help="Optional text or npy output for the predicted and solved boards",
    )
    args = parser.parse_args()

    result = run_pipeline(args.image, model_path=args.model)
    cv2.imwrite(str(args.output), result.overlay)
    print("Predicted board:")
    print(result.board)
    print("Solved board:")
    print(result.solved)
    if args.board_output is not None:
        if args.board_output.suffix.lower() == ".npy":
            np.save(
                args.board_output, {"predicted": result.board, "solved": result.solved}
            )
        else:
            with open(args.board_output, "w", encoding="utf-8") as f:
                f.write("Predicted board:\n")
                np.savetxt(f, result.board, fmt="%d")
                f.write("\nSolved board:\n")
                np.savetxt(f, result.solved, fmt="%d")


if __name__ == "__main__":
    main()
