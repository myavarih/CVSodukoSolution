from pathlib import Path

import numpy as np

from sudoku_cv.phase1 import SudokuGridExtractor, iter_image_paths


def test_order_points_returns_expected_shape():
    points = np.array([[100, 50], [500, 60], [510, 500], [90, 490]], dtype=np.float32)
    ordered = SudokuGridExtractor._order_points(points)
    assert ordered.shape == (4, 2)


def test_split_cells_yields_81_cells():
    extractor = SudokuGridExtractor(warp_size=450)
    image = np.zeros((450, 450, 3), dtype=np.uint8)
    cells = extractor._split_cells(image)
    assert len(cells) == 81


def test_iter_image_paths_accepts_file(tmp_path: Path):
    image = tmp_path / "sample.jpg"
    image.write_bytes(b"fake")
    assert list(iter_image_paths(image)) == [image]
