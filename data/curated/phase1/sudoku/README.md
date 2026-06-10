# Phase 1 Sudoku Split

Combined train/validation/test split for classical CV localization.

- `source_1/` — labeled Sudoku photos with `.dat` grid labels
- `source_2/` — box-annotation localization data from Roboflow
- `source_3/` — procedurally generated Sudoku grids (70/15/15 split)

Each split directory contains `images/` and `labels/` (no manifests).
